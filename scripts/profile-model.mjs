#!/usr/bin/env node
import fs from 'node:fs';
import {createEngine} from '../dist/mlbottleneck-engine.mjs';
import {profileIdealModel} from '../model-ideal-profile.mjs';

try{
  const [planFile,outFile,...rest]=process.argv.slice(2);
  if(!planFile||!outFile||rest.length)throw new Error('Usage: node scripts/profile-model.mjs PLAN.json NEW_REPORT.json');
  const plan=JSON.parse(fs.readFileSync(planFile,'utf8'));
  const snapshot=JSON.parse(fs.readFileSync(new URL('../dist/localmaxxing-snapshot.json',import.meta.url),'utf8'));
  const engine=createEngine({snapshot});
  const report=profileIdealModel(plan.request??plan,engine,plan.options??{});
  fs.writeFileSync(outFile,JSON.stringify(report,null,2)+'\n',{flag:'wx'});
  console.log(JSON.stringify({model:report.request.model,hardware:report.deviceBudgets.map(x=>x.device),planner:report.planner,logicalShapeGraph:!!report.detailedShapeGraph,report:outFile},null,2));
}catch(e){console.error(e.message);process.exitCode=1;}
