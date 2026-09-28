from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from calibration.mj1_degradation_observations import DEGRADATION_FEATURE_NAMES

SBI_FEATURE_NAMES = DEGRADATION_FEATURE_NAMES


def _json_default(value: Any) -> Any:
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _safe_stats(values: np.ndarray, names: list[str] | None = None) -> dict[str, Any]:
    array = np.asarray(values, dtype=float)
    if array.ndim != 2 or array.size == 0:
        return {"columns": 0, "min": [], "max": [], "mean": []}

    columns = array.shape[1]
    labels = names if names and len(names) == columns else [f"col_{idx:03d}" for idx in range(columns)]
    return {
        "columns": columns,
        "names": labels,
        "min": np.nanmin(array, axis=0).tolist(),
        "max": np.nanmax(array, axis=0).tolist(),
        "mean": np.nanmean(array, axis=0).tolist(),
    }


def _parameter_names(project_root: Path) -> list[str]:
    spec_path = project_root / "configs" / "calibration_spec.json"
    if not spec_path.exists():
        return []
    try:
        spec = json.loads(spec_path.read_text())
    except json.JSONDecodeError:
        return []
    return [str(item.get("name", f"param_{idx:03d}")) for idx, item in enumerate(spec)]


def _feature_names(columns: int) -> list[str]:
    if columns <= 0 or columns % len(SBI_FEATURE_NAMES):
        return [f"col_{idx:03d}" for idx in range(columns)]
    return [
        f"cp{checkpoint:03d}_{feature_name}"
        for checkpoint in range(columns // len(SBI_FEATURE_NAMES))
        for feature_name in SBI_FEATURE_NAMES
    ]


def _relative_files(result_dir: Path, subdir: str, suffix: str) -> list[str]:
    root = result_dir / subdir
    if not root.exists():
        return []
    return [str(path.relative_to(result_dir)) for path in sorted(root.glob(f"*{suffix}"))]


def _shard_visualization_token(shard_path: Path) -> str:
    return shard_path.stem.replace("_", "")


def _visualizations_for_shard(result_dir: Path, shard_path: Path) -> dict[str, list[str]]:
    root = result_dir / "visualizations"
    if not root.exists():
        return {"png": [], "json": []}

    token = _shard_visualization_token(shard_path)
    return {
        "png": [str(path.relative_to(result_dir)) for path in sorted(root.glob(f"*{token}*.png"))],
        "json": [str(path.relative_to(result_dir)) for path in sorted(root.glob(f"*{token}*.json"))],
    }


def _sample_rows(theta: np.ndarray, features: np.ndarray) -> list[dict[str, Any]]:
    if theta.ndim != 2:
        return []

    rows = []
    for idx, theta_row in enumerate(theta):
        feature_row = features[idx] if features.ndim == 2 and idx < features.shape[0] else np.asarray([], dtype=float)
        rows.append({
            "index": idx,
            "theta": np.asarray(theta_row, dtype=float).tolist(),
            "features": np.asarray(feature_row, dtype=float).tolist(),
        })
    return rows


def build_sample_index(result_dir: Path | str, project_root: Path | str | None = None) -> dict[str, Any]:
    result_dir = Path(result_dir)
    project_root = Path(project_root) if project_root else Path(__file__).resolve().parents[2]
    shard_dir = result_dir / "sample_shards"
    parameter_names = _parameter_names(project_root)

    shards = []
    total_valid = 0
    for shard_path in sorted(shard_dir.glob("shard_*.npz")) if shard_dir.exists() else []:
        try:
            with np.load(shard_path) as shard:
                theta = np.asarray(shard["theta_train"], dtype=float) if "theta_train" in shard else np.empty((0, 0))
                features = np.asarray(shard["x_train"], dtype=float) if "x_train" in shard else np.empty((0, 0))
        except Exception as exc:
            shards.append({
                "name": shard_path.name,
                "path": str(shard_path.relative_to(result_dir)),
                "valid_samples": 0,
                "error": str(exc),
            })
            continue

        valid_samples = int(theta.shape[0]) if theta.ndim == 2 else 0
        shard_visualizations = _visualizations_for_shard(result_dir, shard_path)
        total_valid += valid_samples
        shards.append({
            "name": shard_path.name,
            "path": str(shard_path.relative_to(result_dir)),
            "valid_samples": valid_samples,
            "theta": _safe_stats(theta, parameter_names),
            "features": _safe_stats(features, _feature_names(features.shape[1] if features.ndim == 2 else 0)),
            "samples": _sample_rows(theta, features),
            "visualizations": shard_visualizations,
        })

    visualization_png = []
    visualization_json = []
    for shard in shards:
        visualization_png.extend(shard.get("visualizations", {}).get("png", []))
        visualization_json.extend(shard.get("visualizations", {}).get("json", []))

    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "result_dir": str(result_dir),
        "sample_shard_dir": str(shard_dir),
        "total_shards": len(shards),
        "total_valid_samples": total_valid,
        "shards": shards,
        "visualizations": {
            "png": visualization_png,
            "json": visualization_json,
        },
    }


def render_index_html(index: dict[str, Any]) -> str:
    embedded = json.dumps(index, ensure_ascii=False, default=_json_default)
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>BetaBattery Surrogate Results</title>
  <style>
    :root {{
      color-scheme: light;
      font-family: Arial, Helvetica, sans-serif;
      background: #f6f7f9;
      color: #18202a;
    }}
    body {{
      margin: 0;
      padding: 28px;
    }}
    main {{
      max-width: 1180px;
      margin: 0 auto;
    }}
    h1 {{
      margin: 0 0 6px;
      font-size: 28px;
      font-weight: 700;
      letter-spacing: 0;
    }}
    .meta {{
      margin: 0 0 24px;
      color: #5b6570;
      font-size: 14px;
    }}
    .metrics {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
      gap: 12px;
      margin-bottom: 22px;
    }}
    .metric, section {{
      background: #ffffff;
      border: 1px solid #d9dee5;
      border-radius: 8px;
      padding: 14px;
    }}
    .metric strong {{
      display: block;
      font-size: 26px;
      margin-top: 4px;
    }}
    section {{
      margin-bottom: 18px;
    }}
    h2 {{
      margin: 0 0 12px;
      font-size: 18px;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 13px;
    }}
    th, td {{
      border-bottom: 1px solid #e3e6eb;
      padding: 8px;
      text-align: left;
      vertical-align: top;
    }}
    th {{
      color: #4b5563;
      font-weight: 600;
    }}
    code {{
      white-space: pre-wrap;
      word-break: break-word;
      font-size: 12px;
    }}
    a {{
      color: #0f6b8f;
    }}
    .gallery {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
      gap: 14px;
    }}
    details {{
      border: 1px solid #e3e6eb;
      border-radius: 8px;
      margin-bottom: 8px;
      padding: 8px;
      background: #fbfcfd;
    }}
    summary {{
      cursor: pointer;
      font-weight: 600;
    }}
    figure {{
      margin: 0;
      border: 1px solid #d9dee5;
      border-radius: 8px;
      overflow: hidden;
      background: #fff;
    }}
    figure img {{
      display: block;
      width: 100%;
      height: auto;
    }}
    figcaption {{
      padding: 8px;
      font-size: 12px;
      color: #4b5563;
      word-break: break-word;
    }}
  </style>
</head>
<body>
  <main>
    <h1>BetaBattery Surrogate Results</h1>
    <p class="meta" id="meta"></p>
    <div class="metrics">
      <div class="metric">Valid samples<strong id="total-valid"></strong></div>
      <div class="metric">Shard files<strong id="total-shards"></strong></div>
      <div class="metric">PNG outputs<strong id="total-png"></strong></div>
      <div class="metric">JSON outputs<strong id="total-json"></strong></div>
    </div>
    <section>
      <h2>Sample Shards</h2>
      <div id="shards"></div>
    </section>
    <section>
      <h2>Visualizations</h2>
      <div class="gallery" id="gallery"></div>
      <div id="json-links"></div>
    </section>
    <section>
      <h2>Sample Details</h2>
      <div id="sample-details"></div>
    </section>
    <section>
      <h2>Raw Index</h2>
      <code id="raw"></code>
    </section>
  </main>
  <script id="sample-index" type="application/json">{embedded}</script>
  <script>
    const index = JSON.parse(document.getElementById('sample-index').textContent);
    document.getElementById('meta').textContent = `Generated at ${{index.generated_at}} from ${{index.result_dir}}`;
    document.getElementById('total-valid').textContent = index.total_valid_samples;
    document.getElementById('total-shards').textContent = index.total_shards;
    document.getElementById('total-png').textContent = index.visualizations.png.length;
    document.getElementById('total-json').textContent = index.visualizations.json.length;
    document.getElementById('raw').textContent = JSON.stringify(index, null, 2);

    const tableRows = index.shards.map((shard) => `
      <tr>
        <td><a href="${{shard.path}}">${{shard.name}}</a></td>
        <td>${{shard.valid_samples ?? 0}}</td>
        <td>${{shard.theta ? shard.theta.columns : 0}}</td>
        <td>${{shard.features ? shard.features.columns : 0}}</td>
        <td><code>${{shard.error || ''}}</code></td>
      </tr>
    `).join('');
    document.getElementById('shards').innerHTML = `
      <table>
        <thead><tr><th>Shard</th><th>Valid samples</th><th>Parameters</th><th>Features</th><th>Error</th></tr></thead>
        <tbody>${{tableRows || '<tr><td colspan="5">No current shard files found.</td></tr>'}}</tbody>
      </table>
    `;

    document.getElementById('gallery').innerHTML = index.visualizations.png.map((path) => `
      <figure>
        <a href="${{path}}"><img src="${{path}}" alt="${{path}}"></a>
        <figcaption>${{path}}</figcaption>
      </figure>
    `).join('') || '<p>No PNG visualizations found.</p>';
    document.getElementById('json-links').innerHTML = index.visualizations.json.map((path) =>
      `<p><a href="${{path}}">${{path}}</a></p>`
    ).join('');

    const sampleDetails = index.shards.map((shard) => {{
      const thetaNames = shard.theta?.names || [];
      const featureNames = shard.features?.names || [];
      const rows = (shard.samples || []).map((sample) => {{
        const thetaText = sample.theta.map((value, idx) =>
          `${{thetaNames[idx] || `theta_${{idx}}`}}=${{Number(value).toPrecision(6)}}`
        ).join('\\n');
        const featureText = sample.features.map((value, idx) =>
          `${{featureNames[idx] || `feature_${{idx}}`}}=${{Number(value).toPrecision(6)}}`
        ).join('\\n');
        return `
          <details>
            <summary>${{shard.name}} sample ${{sample.index}}</summary>
            <h3>Parameters</h3>
            <code>${{thetaText}}</code>
            <h3>Features</h3>
            <code>${{featureText}}</code>
          </details>
        `;
      }}).join('');
      return `<h3>${{shard.name}}</h3>${{rows || '<p>No successful samples found in this shard.</p>'}}`;
    }}).join('');
    document.getElementById('sample-details').innerHTML = sampleDetails || '<p>No current shard files found.</p>';
  </script>
</body>
</html>
"""


def write_result_index(result_dir: Path | str, project_root: Path | str | None = None) -> dict[str, Any]:
    result_dir = Path(result_dir)
    result_dir.mkdir(parents=True, exist_ok=True)
    index = build_sample_index(result_dir=result_dir, project_root=project_root)
    (result_dir / "sample_index.json").write_text(
        json.dumps(index, indent=2, ensure_ascii=False, default=_json_default) + "\n"
    )
    (result_dir / "index.html").write_text(render_index_html(index))
    return index


def main() -> None:
    parser = argparse.ArgumentParser(description="Build an index page for surrogate calibration results.")
    parser.add_argument(
        "--result-dir",
        default=str(Path(__file__).resolve().parents[2] / "results" / "surrogate_calibration"),
    )
    args = parser.parse_args()
    index = write_result_index(args.result_dir)
    print(
        f"Wrote {Path(args.result_dir) / 'sample_index.json'} and {Path(args.result_dir) / 'index.html'} "
        f"for {index['total_valid_samples']} valid sample(s).",
        flush=True,
    )


if __name__ == "__main__":
    main()
