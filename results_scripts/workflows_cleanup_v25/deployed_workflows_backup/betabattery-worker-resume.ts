// Manual-only worker continuation workflow; no triggers, fallback providers or new agent threads.
// Dry-run exercises quota wait and retry without invoking a model.
const {workflow,step,agent,within,wait,store,stop,tags,title} = T3;
const Outcome=Schema.Struct({outcome:Schema.Literals(["done","failed"]),value:Schema.String,reason:Schema.String,threadId:Schema.String});
workflow("betabattery-worker-resume",{
 version:1,
 payload:Schema.Struct({taskId:Schema.String,threadId:Schema.String,brief:Schema.String,dryRun:Schema.Boolean}),
 concurrency:1,
 resumeAfter:[]
},Effect.fn(function*(p,run){
 yield* title("Worker continuation: "+p.taskId);
 yield* tags(["betabattery",p.dryRun?"dry-run":"worker-continuation"]);
 const key="betabattery/worker-resume/"+run.id;
 const thread={threadId:p.threadId};
 const call=(name,brief,simulatedQuota)=>p.dryRun
   ? step(name,{returns:Outcome},Effect.succeed({outcome:simulatedQuota?"failed":"done",value:simulatedQuota?"":"DRY_RUN_PASS",reason:simulatedQuota?"Usage limit reached (simulated)":"",threadId:p.threadId}))
   : within("betabattery-worker-model",{limit:1},agent.try(name,{thread,brief,timeout:"2 hours"})).pipe(Effect.map(x=>({outcome:x.outcome,value:x.outcome==="done"?String(x.value):"",reason:x.outcome==="failed"?String(x.reason):"",threadId:x.thread?.threadId??""})));
 yield* step("register",{returns:Schema.String},Effect.gen(function*(){
   yield* store.entry(key+"/thread",Schema.String).set(p.threadId);
   return p.threadId;
 }));
 // One manual launch may make at most two named agent calls. Engine's own crash retry can still occur.
 let result=yield* call("continue-original",p.brief,true);
 if(result.threadId && result.threadId!==p.threadId) return yield* stop("Thread identity mismatch; do not migrate");
 if(result.outcome==="failed"){
   if(!/usage limit|quota|rate.?limit|429|usage.?cap|resource.exhausted|额度/i.test(result.reason)) return yield* stop("Non-quota failure: "+result.reason);
   yield* step("save-quota-block",{returns:Schema.String},Effect.gen(function*(){
      yield* store.entry(key+"/quota-reason",Schema.String).set(result.reason);
      return result.reason;
   }));
   // Outside the pool: waiting for quota consumes no agent slot.
   const signal=yield* wait("quota-ready",{returns:Schema.Struct({event:Schema.Literal("quota-ready"),taskId:Schema.String}),timeout:"14 days"});
   if(Option.isNone(signal)) return yield* stop("Quota wait expired; preserve original thread");
   if(signal.value.taskId!==p.taskId) return yield* stop("Signal task ID mismatch");
   result=yield* call("resume-original", "Continue the same task from its latest saved worktree, commit, and job IDs. Do not restart completed work or duplicate running/completed jobs. "+p.brief,false);
 }
 if(result.outcome!=="done") return yield* stop("Continuation did not complete: "+result.reason);
 if(result.threadId!==p.threadId) return yield* stop("Thread identity could not be verified");
 return yield* step("finish",{returns:Schema.Struct({taskId:Schema.String,threadId:Schema.String,value:Schema.String,dryRun:Schema.Boolean})},Effect.succeed({taskId:p.taskId,threadId:p.threadId,value:result.value,dryRun:p.dryRun}));
}));
