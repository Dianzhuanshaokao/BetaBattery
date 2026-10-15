"""Train the 200D -> 11D SNPE/NSF posterior from the frozen success-conditioned dataset.

Why this module drives sbi's epoch function instead of calling ``SNPE_C.train()``
--------------------------------------------------------------------------------
The confirmed recipe is the authors' own: a fixed 200 epochs on the whole 90 % train
split, last-epoch weights, and ``validation_fraction = 0`` so that no row is diverted
into an internal early-stopping carve. Stock ``sbi`` 0.26.1 cannot express that:
``TrainConfig.__post_init__`` (``sbi/inference/trainers/_contracts.py``) raises
``validation_fraction must be strictly between 0 and 1`` before the first epoch, and the
only legal substitutes either steal rows from training or let a validation loss decide
which epoch's weights survive.

So the outer loop lives here while the epoch itself does not: ``_train_epochs`` calls
``SNPE_C._train_epoch`` -- sbi's own implementation -- with the same ``Adam``,
``drop_last=True`` ``DataLoader`` and ``clip_grad_norm_`` it would have used. What this
module owns is only what ``train()`` refuses to do: run exactly ``max_num_epochs``
epochs over the full training split and keep the last epoch's weights. Every row is
offered every epoch; ``drop_last`` then discards the final partial batch, so 44,544 of the
44,773 rows reach the optimizer per epoch (recorded as ``rows_withheld_from_training``).
``_all_rows_loader``
mirrors sbi's four dataloader kwargs verbatim (``BaseTrainer.get_dataloaders``) for the
``validation_fraction = 0`` case.

The trained flow is ``q(theta | x)`` under the round-0 SNPE-C objective
``-log q(theta | x)``. The prior is provably absent from that objective
(``npe_base._loss`` takes the ``self._round == 0`` branch), so the plain-box training
prior is not a modelling choice smuggled into the loss -- it is only the support that
``sbi`` can transform. The exact physical region is applied afterwards by
``sbi_0p1c_posterior``.

Nothing here is authorized by default. ``validate_training_config`` refuses to reach any
torch code unless the config carries an explicit human authorization.

Surviving a long run
--------------------
The published run root appears only once the final epoch has returned, so a job that dies
at epoch 199 would otherwise leave nothing behind -- not even a loss curve, and the
weights would be gone. ``train_posterior`` therefore opens ``<output_root>/training.progress``
*before* the first epoch and keeps two things there: ``epochs.jsonl``, one fsynced line per
epoch, and ``checkpoint.pt``, a rolling recovery snapshot rewritten every
``checkpoint_every_epochs`` epochs. Both live outside the published run, which they neither
appear in nor perturb: the callbacks only read from the network and the optimizer.

The checkpoint is a recovery artifact, not a resume mechanism: ``RESUME_SUPPORTED`` is
``False`` and no code path reads the file back. Resuming would have to reproduce the
sampler's RNG stream exactly or it would quietly stop being the registered recipe, which is
a separate decision. The snapshot does carry the optimizer state and the RNG states so that
decision can be made from evidence later, plus the estimator spec and the seed so the flow
it belongs to can be rebuilt without the training config.

A snapshot lands on every completed multiple of the interval, so under the registered recipe
(200 epochs, interval 10) the last one falls on epoch 200 and duplicates the published
weights. That redundancy is deliberate rather than a mistake to design away: ``results/`` is
gitignored, so the checkpoint is the only second copy of the weights that exists. The
published run stays the authoritative artifact because it is the only one carrying the spec,
the configs, the report and the hashes, and the only path ``Sbi0p1cPosterior.load`` reads.
"""

import importlib.metadata
import json
import os
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np

from calibration.sbi_0p1c_observation import load_config, sha256, validate_output_root
from calibration.sbi_0p1c_posterior import build_network_builder, build_prior, physical_domain_mask
from calibration.sbi_0p1c_prior import PHYSICAL_PRIOR, validate_prior


ROOT = Path(__file__).resolve().parents[2]
TRAINING_SCOPE = "sbi_0p1c_snpe_nsf_training"
OUTPUT_NAME = "training"
PROGRESS_NAME = "training.progress"
EPOCH_LOG_NAME = "epochs.jsonl"
CHECKPOINT_NAME = "checkpoint.pt"
RESUME_SUPPORTED = False
ARTIFACTS = ("estimator.pt", "estimator_spec.json", "training_report.json",
             "training_config.json", "base_config.json")
SOURCE_PATHS = (
    "src/calibration/sbi_0p1c_training.py",
    "src/calibration/sbi_0p1c_posterior.py", "src/calibration/sbi_0p1c_prior.py",
    "src/calibration/sbi_0p1c_observation.py", "configs/cell_specs/lg_mj1_spec.py",
    "scripts/run_sbi_0p1c_training.py", "slurm/sbi_0p1c_training.sbatch",
)
PACKAGES = ("numpy", "torch", "sbi", "nflows")
AUTHORIZATION_SCOPES = ("registered_recipe", "smoke")
# A clearance to poke the cuda path is not a clearance to train the model. The cap is a
# module constant rather than a config field so that widening it is a visible code change
# and not a one-word edit to a file whose text already says "smoke".
SMOKE_EPOCH_CAP = 5
LOSS_PROVENANCE = ("round-0 SNPE-C conditional NLL -log q(theta|x); the prior is provably absent from this "
                   "objective (sbi npe_base._loss takes the self._round == 0 branch), so the plain-box training "
                   "prior supplies only the transformable support and never enters the loss")
OUTER_LOOP_PROVENANCE = ("SNPE_C._train_epoch driven directly: TrainConfig rejects validation_fraction=0, so the "
                         "fixed-epoch/no-early-stopping recipe cannot be expressed through SNPE_C.train()")


def _utc():
    return datetime.now(timezone.utc).isoformat()


def _versions():
    return {name: importlib.metadata.version(name) for name in PACKAGES}


def _publish(temporary, path):
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    os.replace(temporary, path)


def _write_json(path, data):
    """Publish one JSON file atomically; the target must not already exist."""
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", prefix=".atomic_", suffix=".tmp", dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(data, handle, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        _publish(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _copy_with_fsync(source, destination):
    """Publish a byte-identical copy of a config, flushed to disk, not merely closed.

    ``shutil.copyfile`` closes the destination but never asks the kernel to write it out, so a
    power cut between the copy and the staging rename could leave a zero-length
    ``base_config.json`` beside a fully trained ``estimator.pt``. The published weight file and
    the two configs are flushed the same way for the same reason.
    """
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(prefix=".atomic_", suffix=".tmp", dir=destination.parent,
                                         delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(Path(source).read_bytes())
            handle.flush()
            os.fsync(handle.fileno())
        _publish(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _nvidia_driver_version():
    """The driver string the sbatch already prints into the job log; None where it cannot be read."""
    try:
        completed = subprocess.run(("nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"),
                                   capture_output=True, text=True, timeout=30, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    lines = completed.stdout.strip().splitlines()
    return lines[0].strip() if lines else None


def _device_identity(device):
    """Which card actually trained the flow, recorded in the artifact and not only in the log.

    ``registered_recipe_reproduced`` compares the device *string* against the config, which cannot
    tell an RTX 3080 Ti from anything else spelled ``cuda``. The driver version is read from
    ``nvidia-smi`` because torch does not expose it.
    """
    import torch

    identity = {
        "requested": device,
        "torch_cuda_version": torch.version.cuda,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "deterministic_algorithms_note": "not enabled: torch.use_deterministic_algorithms is not part of the "
                                         "registered recipe, and switching it on changes which kernels run rather "
                                         "than merely recording which ones did",
    }
    if device == "cuda" and torch.cuda.is_available():
        properties = torch.cuda.get_device_properties(0)
        identity.update({
            "gpu_name": torch.cuda.get_device_name(0),
            "gpu_count": torch.cuda.device_count(),
            "gpu_total_memory_bytes": int(properties.total_memory),
            "gpu_compute_capability": [int(properties.major), int(properties.minor)],
            "cudnn_version": torch.backends.cudnn.version(),
            "driver_version": _nvidia_driver_version(),
        })
    return identity


def _write_torch(path, payload, *, replace=False):
    """Write a torch payload atomically.

    ``replace=False`` publishes a new artifact and refuses an existing target, while the
    rolling checkpoint passes ``replace=True`` because overwriting it is the whole point.
    The refusal is a courtesy, not a lock: it is a check followed by ``os.replace``, so a
    second writer against the same output root could still slip through the window. The
    module's contract is one writer per output root -- ``train_posterior`` refuses a run
    root that already exists -- and this check serves that contract, not a stronger one.
    """
    if not replace:
        # Fast, readable refusal before a multi-megabyte write; _publish re-checks atomically.
        if path.exists():
            raise FileExistsError(f"refusing to overwrite {path}")
    temporary = None
    try:
        import torch

        with tempfile.NamedTemporaryFile(prefix=".atomic_", suffix=".tmp", dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        if replace:
            os.replace(temporary, path)
        else:
            _publish(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


class _ProgressLog:
    """Append-only, fsynced epoch record kept outside the published run root.

    Opened before the first epoch ("x" mode, so an earlier attempt's log is never appended
    to) and flushed after every one. A run that dies mid-epoch therefore still shows which
    epochs completed and what they cost.
    """

    def __init__(self, path):
        self.path = Path(path)
        self._handle = self.path.open("x", encoding="utf-8")

    def record(self, payload):
        self._handle.write(json.dumps(payload, allow_nan=False) + "\n")
        self._handle.flush()
        os.fsync(self._handle.fileno())

    def close(self):
        self._handle.close()

    def __enter__(self):
        return self

    def __exit__(self, *exception):
        self.close()


def _format_duration(seconds):
    seconds = max(0, int(round(seconds)))
    return f"{seconds // 3600:d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


def validate_training_config(config_path, training, *, epochs=None):
    """Refuse anything but the exact, human-authorized training contract.

    The authorization gate comes first and is absolute: without an explicit
    ``approved``/``training_allowed``/``authorization`` triple this raises before a
    single tensor is allocated. ``authorization_scope`` says what that authorization
    covers: ``registered_recipe`` carries the full run and anything shorter, while
    ``smoke`` covers only an explicitly short run, so clearing the cuda path for two
    epochs can never be stretched into the 200-epoch recipe.
    """
    if training.get("approved") is not True or training.get("training_allowed") is not True:
        raise ValueError("training is not authorized: set approved and training_allowed true in the training "
                         "config after signing off .superpowers/specs/sbi_0p1c_trainer.md")
    if not isinstance(training.get("authorization"), str) or not training["authorization"].strip():
        raise ValueError("training is not authorized: 'authorization' must name the human who approved the recipe")
    if training.get("scope") != TRAINING_SCOPE or training.get("experiment") != "SBI_0.1C":
        raise ValueError("unexpected training config scope")
    if sha256(config_path) != training.get("base_config_sha256"):
        raise ValueError("base prior/protocol config changed since the training contract was registered")
    config = load_config(config_path)
    if config["prior"]["kind"] != PHYSICAL_PRIOR:
        raise ValueError("training requires the confirmed joint physical prior")

    flow = training.get("flow")
    if not isinstance(flow, dict) or flow.get("method") != "SNPE" or flow.get("model") != "nsf":
        raise ValueError("training requires the SNPE-C neural spline flow")
    if flow.get("z_score_x") != "none":
        raise ValueError("z_score_x must be 'none': the registered 'structured' option collapses all 200 "
                         "observation dims onto one scalar mean/std")
    if flow.get("z_score_theta") != "independent":
        raise ValueError("z_score_theta must z-score the 11 model coordinates independently")
    for key in ("hidden_features", "num_transforms", "num_bins"):
        if type(flow.get(key)) is not int or flow[key] < 1:
            raise ValueError(f"invalid flow field: {key}")
    embedding = flow.get("embedding")
    if (not isinstance(embedding, dict) or embedding.get("kind") != "fc" or embedding.get("input_dim") != 200
            or type(embedding.get("output_dim")) is not int or embedding["output_dim"] < 1
            or type(embedding.get("num_layers")) is not int or embedding["num_layers"] < 1
            or type(embedding.get("num_hiddens")) is not int or embedding["num_hiddens"] < 1):
        raise ValueError("the observation embedding must be an FC stack taking the flattened 200D RPT encoding")

    run = training.get("training")
    if not isinstance(run, dict):
        raise ValueError("missing training block")
    for key in ("max_num_epochs", "training_batch_size", "seed"):
        if type(run.get(key)) is not int or isinstance(run.get(key), bool) or run[key] < (0 if key == "seed" else 1):
            raise ValueError(f"invalid integer training field: {key}")
    for key in ("learning_rate", "clip_max_norm"):
        if not isinstance(run.get(key), (int, float)) or isinstance(run.get(key), bool) or run[key] <= 0:
            raise ValueError(f"invalid positive training field: {key}")
    if type(run.get("checkpoint_every_epochs")) is not int or run["checkpoint_every_epochs"] < 1:
        # An engineering knob, not a recipe value: it only sets how often a recovery
        # snapshot is rewritten, and never touches the loss, the rows or the weights.
        raise ValueError("invalid integer training field: checkpoint_every_epochs")
    if training.get("authorization_scope") not in AUTHORIZATION_SCOPES:
        raise ValueError(f"authorization_scope must be one of {AUTHORIZATION_SCOPES}")
    if epochs is not None and int(epochs) < 1:
        # Refused here rather than inside train_flow: by then the progress directory would
        # already exist and would block the retry.
        raise ValueError(f"epochs must be positive, got {epochs}")
    if training["authorization_scope"] == "smoke" and (epochs is None or int(epochs) > SMOKE_EPOCH_CAP):
        raise ValueError(f"a 'smoke' authorization covers at most {SMOKE_EPOCH_CAP} epochs and only when "
                         "--epochs asks for them explicitly; the registered recipe needs its own sign-off")
    if run.get("validation_fraction") != 0:
        raise ValueError("the confirmed recipe keeps validation_fraction at 0: no training row may be diverted "
                         "to an internal early-stopping carve and the frozen holdout must stay unseen")
    if run.get("device") not in ("cuda", "cpu"):
        raise ValueError("device must be 'cuda' or 'cpu'")

    if not isinstance(training.get("dataset_root"), str) or not training["dataset_root"]:
        raise ValueError("training config must name the frozen dataset root")
    if not isinstance(training.get("dataset_manifest_sha256"), str):
        raise ValueError("training config must pin the frozen dataset manifest hash")
    if not isinstance(training.get("dataset_files_sha256"), dict):
        raise ValueError("training config must pin the frozen dataset file hashes")
    if set(training["dataset_files_sha256"]) != set(DATASET_FILES):
        raise ValueError("training config must pin exactly the frozen dataset file set")
    return config


def resolve_dataset_root(value):
    """The config records a repo-relative dataset root; absolute paths pass through."""
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def _noop_tracker():
    """sbi builds a TensorBoard writer from ``_default_tracker``; this loop logs nothing."""
    class _NoopTracker:
        def log_metric(self, *args, **kwargs):
            pass

        def flush(self):
            pass

    return _NoopTracker()


def _all_rows_loader(theta, x, batch_size):
    """Mirror sbi's dataloader kwargs for the ``validation_fraction = 0`` case.

    ``min(batch_size, num_training_examples)``, ``drop_last=True`` and a
    ``SubsetRandomSampler`` over every row are copied from
    ``BaseTrainer.get_dataloaders``; the subset is simply all rows.
    """
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    from torch.utils.data.sampler import SubsetRandomSampler

    rows = theta.shape[0]
    dataset = TensorDataset(theta, x, torch.ones(rows, 1, dtype=torch.bool))
    return DataLoader(dataset, batch_size=min(int(batch_size), rows), drop_last=True,
                      sampler=SubsetRandomSampler(list(range(rows))))


def _train_epochs(inference, loader, *, epochs, clip_max_norm, on_epoch=None):
    """Run ``epochs`` epochs through sbi's own ``_train_epoch``; the last epoch's weights survive.

    ``on_epoch`` is called after every epoch with ``{"epoch", "of", "loss", "elapsed_s",
    "optimizer_steps", "network", "optimizer"}``. This loop is the only place that knows an
    epoch ended, so both the live log and the periodic checkpoint hang off that callback.
    """
    import torch

    from sbi.inference.trainers._contracts import LossArgsNPE

    device = inference._device
    loss_args = LossArgsNPE(
        proposal=inference._prior,
        calibration_kernel=lambda x: torch.ones([len(x)], device=device),
        force_first_round_loss=False,
    )
    losses = []
    for epoch in range(1, epochs + 1):
        started = time.time()
        inference._neural_net.train()
        losses.append(float(inference._train_epoch(loader, clip_max_norm, loss_args)))
        if on_epoch is not None:
            on_epoch({"epoch": epoch, "of": epochs, "loss": losses[-1], "elapsed_s": time.time() - started,
                      "optimizer_steps": epoch * len(loader), "network": inference._neural_net,
                      "optimizer": inference.optimizer})
    return losses


def train_flow(spec, prior, theta, x, run, *, device, epochs=None, on_epoch=None):
    """Build the flow, train it for exactly ``epochs`` epochs on every row, return it.

    ``epochs`` defaults to the configured ``max_num_epochs``. Any other value is a
    deliberate short run and is flagged as such by the caller. ``on_epoch`` is forwarded
    to :func:`_train_epochs`.
    """
    import torch

    from sbi.inference import NPE_C

    total = int(run["max_num_epochs"]) if epochs is None else int(epochs)
    if total < 1:
        raise ValueError("epochs must be positive")

    seed = int(run["seed"])
    torch.manual_seed(seed)
    if torch.initial_seed() != seed:
        raise RuntimeError("the global torch seed did not take; the epoch shuffle would not be reproducible")
    inference = NPE_C(prior=prior, density_estimator=build_network_builder(spec), device=device,
                      logging_level="WARNING", tracker=_noop_tracker(), show_progress_bars=False)
    theta_tensor = torch.as_tensor(np.ascontiguousarray(theta), dtype=torch.float32)
    x_tensor = torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float32)
    inference._neural_net = build_network_builder(spec)(theta_tensor, x_tensor).to(device)
    inference._round = 0
    inference.optimizer = torch.optim.Adam(list(inference._neural_net.parameters()), lr=float(run["learning_rate"]))

    loader = _all_rows_loader(theta_tensor, x_tensor, run["training_batch_size"])
    losses = _train_epochs(inference, loader, epochs=total, clip_max_norm=float(run["clip_max_norm"]),
                           on_epoch=on_epoch)
    inference._neural_net.eval()
    return inference._neural_net, losses, len(loader), loader.batch_size


def estimator_spec(training, config):
    """The minimal record needed to rebuild the exact flow before loading its weights."""
    flow = training["flow"]
    return {
        "model": flow["model"], "z_score_theta": flow["z_score_theta"], "z_score_x": flow["z_score_x"],
        "hidden_features": flow["hidden_features"], "num_transforms": flow["num_transforms"],
        "num_bins": flow["num_bins"], "embedding": dict(flow["embedding"]),
        "parameter_count": 11, "observation_dim": 200,
        "sampling_bounds": [[float(low), float(high)] for low, high in validate_prior(config)],
    }


def train_posterior(config_path, training_config_path, output_root, *, device=None, epochs=None):
    """Train and publish the 11D SNPE/NSF posterior into ``output_root/training``.

    ``device`` and ``epochs`` exist for short verification runs. Both are recorded, and
    the published manifest states whether the run reproduced the registered recipe.
    """
    config_path, training_config_path = Path(config_path), Path(training_config_path)
    output = validate_output_root(output_root)
    target = output / OUTPUT_NAME
    if target.exists():
        raise FileExistsError(f"refusing to overwrite {target}")
    training = json.loads(training_config_path.read_text())
    config = validate_training_config(config_path, training, epochs=epochs)

    dataset = load_frozen_dataset(resolve_dataset_root(training["dataset_root"]),
                                  manifest_sha256=training["dataset_manifest_sha256"],
                                  files_sha256=training["dataset_files_sha256"])
    theta_train, x_train = dataset["theta_train"], dataset["x_train"]
    if not physical_domain_mask(theta_train, config).all():
        raise ValueError("a frozen training coordinate left the physical region; the train distribution is no "
                         "longer the region-conditioned one the flow is meant to represent")
    if not physical_domain_mask(dataset["theta_validation"], config).all():
        raise ValueError("a frozen validation coordinate left the physical region")

    import torch

    run = training["training"]
    resolved = run["device"] if device is None else str(device)
    spec = estimator_spec(training, config)
    interval = int(run["checkpoint_every_epochs"])
    # Snapshot the sources before the first epoch, not after the last. A hash taken at publish time
    # describes whatever the tree looks like then, which is not necessarily what ran: this module's
    # own test count once came out one short because a test file was written mid-run. The end of the
    # run re-hashes and records any file that moved, so a mid-run edit shows up in the artifact
    # instead of being silently absorbed into it.
    source_sha256 = {name: sha256(ROOT / name) for name in SOURCE_PATHS}

    progress = target.parent / PROGRESS_NAME
    if progress.exists():
        raise FileExistsError(f"refusing to reuse {progress}: it is the audit trail of an earlier attempt; "
                              "move it aside to keep it, or rename it, before retrying")
    progress.mkdir(parents=True, exist_ok=False)
    epoch_times, seen_losses, checkpoints_written = [], [], 0

    def on_epoch(record):
        nonlocal checkpoints_written
        epoch_times.append(record["elapsed_s"])
        seen_losses.append(record["loss"])
        median = float(np.median(epoch_times))
        progress_log.record({"epoch": record["epoch"], "of": record["of"], "loss": record["loss"],
                             "elapsed_s": record["elapsed_s"], "median_elapsed_s": median,
                             "optimizer_steps": record["optimizer_steps"]})
        print(f"epoch {record['epoch']}/{record['of']} loss={record['loss']:.6f} "
              f"elapsed={record['elapsed_s']:.1f}s eta={_format_duration(median * (record['of'] - record['epoch']))}",
              flush=True)
        if record["epoch"] % interval == 0:
            # A recovery snapshot of a completed interval. When the interval divides the run
            # this lands on the final epoch and duplicates the published weights, which is
            # wanted: results/ is gitignored, so it is the only second copy that exists.
            _write_torch(progress / CHECKPOINT_NAME, {
                "schema_version": 1, "experiment": "SBI_0.1C", "scope": TRAINING_SCOPE,
                "written_utc": _utc(), "epoch": record["epoch"], "epochs_planned": record["of"],
                "seed": int(run["seed"]), "estimator_spec": spec,
                "optimizer_steps": record["optimizer_steps"], "losses": list(seen_losses),
                "network_state_dict": record["network"].state_dict(),
                "optimizer_state_dict": record["optimizer"].state_dict(),
                "torch_rng_state": torch.get_rng_state(),
                "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                "resume_supported": RESUME_SUPPORTED,
            }, replace=True)
            checkpoints_written += 1

    started = time.time()
    with _ProgressLog(progress / EPOCH_LOG_NAME) as progress_log:
        try:
            network, losses, steps_per_epoch, batch_size = train_flow(spec, build_prior(config, resolved), theta_train,
                                                                     x_train, run, device=resolved, epochs=epochs,
                                                                     on_epoch=on_epoch)
        except BaseException:
            print(f"training did not finish; its epoch log and last checkpoint are at {progress}",
                  file=sys.stderr, flush=True)
            raise
    wall = time.time() - started
    override = (resolved != run["device"]) or (epochs is not None and int(epochs) != int(run["max_num_epochs"]))

    report = {
        "schema_version": 1, "experiment": "SBI_0.1C", "dataset_role": "Joule-adapted",
        "status": "training_complete", "scope": TRAINING_SCOPE, "created_utc": _utc(),
        "device": resolved, "config_device": run["device"], "device_matches_config": resolved == run["device"],
        "epochs": len(losses), "epochs_planned": int(run["max_num_epochs"]),
        "epochs_overridden": epochs is not None and int(epochs) != int(run["max_num_epochs"]),
        "registered_recipe_reproduced": not override,
        "training_batch_size": batch_size, "configured_batch_size": int(run["training_batch_size"]),
        "steps_per_epoch": steps_per_epoch, "optimizer_steps": len(losses) * steps_per_epoch,
        "rows_per_epoch": steps_per_epoch * batch_size,
        "learning_rate": float(run["learning_rate"]), "clip_max_norm": float(run["clip_max_norm"]),
        "seed": int(run["seed"]),
        "train_loss_per_epoch": losses, "final_train_loss": losses[-1] if losses else None,
        "training_example_count": int(theta_train.shape[0]),
        "validation_example_count": int(dataset["theta_validation"].shape[0]),
        "rows_withheld_from_training": int(theta_train.shape[0]) - steps_per_epoch * batch_size,
        "validation_fraction_config": run["validation_fraction"],
        "sbi_train_entry_point_used": False, "outer_loop": OUTER_LOOP_PROVENANCE,
        "last_epoch_weights_kept": True,
        "loss": LOSS_PROVENANCE,
        "checkpoint_every_epochs": interval, "checkpoints_written": checkpoints_written,
        "progress_directory": progress.as_posix(), "resume_supported": RESUME_SUPPORTED,
        "epoch_time_s": {"first": epoch_times[0], "median": float(np.median(epoch_times)),
                         "last": epoch_times[-1]},
        "solver_success_conditioned_dataset": True,
        "failure_selection_effect": dataset["metadata"]["failure_selection_effect"],
        "dataset": dataset["metadata"],
        "source_sha256": source_sha256,
        "source_drift_during_training": sorted(name for name in SOURCE_PATHS
                                               if sha256(ROOT / name) != source_sha256[name]),
        "device_identity": _device_identity(resolved),
        "config_sha256": {"base_config.json": sha256(config_path),
                          "training_config.json": sha256(training_config_path)},
        "package_versions": _versions(),
        "wall_time_s": wall,
        "real_cells_used_for_training": False,
        "posterior_generated": False, "scientific_acceptance": False,
    }

    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".training_staging_", dir=output) as staging:
        stage = Path(staging)
        _write_torch(stage / "estimator.pt", network.state_dict())
        _write_json(stage / "estimator_spec.json", spec)
        _copy_with_fsync(config_path, stage / "base_config.json")
        _copy_with_fsync(training_config_path, stage / "training_config.json")
        _write_json(stage / "training_report.json", report)
        manifest = {
            "schema_version": 1, "experiment": "SBI_0.1C", "dataset_role": "Joule-adapted",
            "status": "training_complete", "scope": TRAINING_SCOPE, "created_utc": report["created_utc"],
            "device": resolved, "registered_recipe_reproduced": not override,
            "registered_recipe_deviations": [item for item, deviated in
                                             (("device", resolved != run["device"]),
                                              ("epochs", epochs is not None and int(epochs) != int(run["max_num_epochs"])))
                                             if deviated],
            "run_root": target.as_posix(),
            "progress_directory": progress.as_posix(),
            "checkpoint_every_epochs": interval, "checkpoints_written": checkpoints_written,
            "resume_supported": RESUME_SUPPORTED,
            "dataset_manifest_sha256": dataset["metadata"]["dataset_manifest_sha256"],
            "source_sha256": report["source_sha256"],
            "files_sha256": {name: sha256(stage / name) for name in ARTIFACTS},
            "posterior_generated": False, "scientific_acceptance": False,
        }
        _write_json(stage / "manifest.json", manifest)
        if target.exists():
            raise FileExistsError(f"refusing to overwrite {target}")
        stage.rename(target)
    return manifest


# Frozen dataset identity and validation are part of the training-input workflow.
DATASET_FILES = ("completed_samples.npz", "train_ids.npy", "validation_ids.npy", "attempts.json")

DATASET_STATUS = "simulation_dataset_complete"

OBSERVATION_FLATTEN_ORDER = "row-major over (100, 2) -> [Q_0, V_0, Q_1, V_1, ..., Q_99, V_99]"

COORDINATE_SEMANTICS = ("sampling coordinates exactly as stored in the frozen candidates; dims 0,1,2,3,6 are log10, "
                        "dims 4,5,7,8,9,10 are linear; never decoded to physical units at train time")


def verify_frozen_dataset(dataset_root, *, manifest_sha256=None, files_sha256=None):
    """Re-hash the published dataset and refuse anything that no longer matches."""
    root = Path(dataset_root)
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"missing frozen dataset manifest: {manifest_path}")
    digest = sha256(manifest_path)
    if manifest_sha256 is not None and digest != manifest_sha256:
        raise ValueError("frozen dataset manifest changed")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("status") != DATASET_STATUS:
        raise ValueError(f"dataset is not {DATASET_STATUS}: {manifest.get('status')!r}")
    if manifest.get("solver_success_conditioned_dataset") is not True:
        raise ValueError("dataset is not flagged success-conditioned; refusing to train blind to the selection effect")
    expected = manifest.get("files_sha256")
    if not isinstance(expected, dict) or set(expected) != set(DATASET_FILES):
        raise ValueError("frozen dataset does not declare exactly the expected file set")
    for name, recorded in expected.items():
        if sha256(root / name) != recorded:
            raise ValueError(f"frozen dataset file changed: {name}")
    if files_sha256 is not None and dict(files_sha256) != expected:
        raise ValueError("registered dataset file hashes changed")
    return manifest, digest


def _load_split_ids(path, name):
    """Load a split file. These are a seeded permutation, so they are NOT sorted."""
    ids = np.load(path, allow_pickle=False)
    if ids.ndim != 1 or len(ids) == 0 or ids.dtype != np.int64:
        raise ValueError(f"{name} must be a non-empty 1D int64 array")
    if len(np.unique(ids)) != len(ids):
        raise ValueError(f"{name} contains duplicate candidate ids")
    return ids


def _map_rows(candidate_ids, ids, name):
    """Map global candidate ids to compact rows. Only candidate_ids is ordered."""
    if np.any(ids < candidate_ids[0]) or np.any(ids > candidate_ids[-1]):
        raise ValueError(f"{name} reference candidate ids outside the frozen range")
    rows = np.searchsorted(candidate_ids, ids)
    if not np.array_equal(candidate_ids[rows], ids):
        raise ValueError(f"{name} reference candidate ids that are not in the frozen sample set")
    return rows


def load_frozen_dataset(dataset_root, *, manifest_sha256=None, files_sha256=None):
    """Return float32 training/validation pairs plus the provenance of the split."""
    root = Path(dataset_root)
    manifest, digest = verify_frozen_dataset(root, manifest_sha256=manifest_sha256, files_sha256=files_sha256)
    with np.load(root / "completed_samples.npz", allow_pickle=False) as data:
        candidate_ids, theta, observations = data["candidate_ids"], data["theta"], data["observations"]
    if candidate_ids.ndim != 1 or candidate_ids.dtype != np.int64 or len(candidate_ids) == 0:
        raise ValueError("candidate ids must be a non-empty 1D int64 array")
    if np.any(np.diff(candidate_ids) <= 0):
        raise ValueError("candidate ids must be strictly increasing")
    if theta.shape != (len(candidate_ids), 11) or theta.dtype != np.float64 or not np.isfinite(theta).all():
        raise ValueError("theta must be a finite (N, 11) float64 array")
    if (observations.shape != (len(candidate_ids), 100, 2) or observations.dtype != np.float32
            or not np.isfinite(observations).all()):
        raise ValueError("observations must be a finite (N, 100, 2) float32 array")

    train_ids = _load_split_ids(root / "train_ids.npy", "train ids")
    validation_ids = _load_split_ids(root / "validation_ids.npy", "validation ids")
    if len(np.intersect1d(train_ids, validation_ids)):
        raise ValueError("train and validation candidate ids overlap")
    if len(train_ids) + len(validation_ids) != len(candidate_ids):
        raise ValueError("train+validation do not cover every successful candidate")
    if manifest.get("training_count") != len(train_ids) or manifest.get("validation_count") != len(validation_ids):
        raise ValueError("split sizes disagree with the frozen manifest")

    train_rows = _map_rows(candidate_ids, train_ids, "train ids")
    validation_rows = _map_rows(candidate_ids, validation_ids, "validation ids")
    covered = np.sort(np.concatenate((train_rows, validation_rows)))
    if not np.array_equal(covered, np.arange(len(candidate_ids))):
        raise ValueError("train/validation rows are not a partition of the successful samples")

    flat = np.ascontiguousarray(observations.reshape(len(candidate_ids), -1), dtype=np.float32)
    if flat.shape[1] != 200:
        raise ValueError("flattened observations must be 200D")
    metadata = {
        "dataset_root": root.as_posix(), "dataset_manifest_sha256": digest,
        "dataset_files_sha256": manifest["files_sha256"],
        "run_manifest_sha256": manifest["run_manifest_sha256"],
        "candidate_count": manifest["candidate_count"], "completed_count": manifest["completed_count"],
        "forward_failed_count": manifest["forward_failed_count"],
        "solver_success_conditioned_dataset": True,
        "failure_selection_effect": manifest.get("failure_selection_effect"),
        "train_count": len(train_ids), "validation_count": len(validation_ids),
        "observation_flatten_order": OBSERVATION_FLATTEN_ORDER, "coordinates": COORDINATE_SEMANTICS,
    }
    return {
        "theta_train": np.ascontiguousarray(theta[train_rows], dtype=np.float32),
        "x_train": np.ascontiguousarray(flat[train_rows], dtype=np.float32),
        "theta_validation": np.ascontiguousarray(theta[validation_rows], dtype=np.float32),
        "x_validation": np.ascontiguousarray(flat[validation_rows], dtype=np.float32),
        "train_ids": train_ids, "validation_ids": validation_ids,
        "candidate_ids": candidate_ids, "theta": theta, "metadata": metadata,
    }
