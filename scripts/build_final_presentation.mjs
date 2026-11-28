import fs from 'node:fs/promises';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
const root=process.cwd();
const runtime=JSON.parse(await fs.readFile(path.join(root,'.codex-build/final_presentation/runtime.json'),'utf8'));
process.env.RUNTIME_NODE_MODULES=runtime.node_modules;
const {Presentation,PresentationFile}=await import(pathToFileURL(path.join(runtime.node_modules,'@oai/artifact-tool/dist/artifact_tool.mjs')).href);
const {finalizePresentation,applyPresentationChartFont}=await import(pathToFileURL(path.join(runtime.skill_dir,'container_tools/artifact_tool_utils.mjs')).href);
const arg=name=>{const i=process.argv.indexOf(name);return i<0?undefined:process.argv[i+1];};
const data=JSON.parse(await fs.readFile(path.resolve(arg('--evidence')??path.join(root,'deliverables/presentation_draft/evidence.json')),'utf8'));
const dir=path.resolve(arg('--output')??path.join(root,'deliverables/presentation_draft'));
const build=path.resolve(arg('--build-dir')??path.join(root,'.codex-build/final_presentation'));
const pptxName=data.recovery_final?'transnet_presentation_final.pptx':'transnet_presentation_draft.pptx';
const pdfName=data.recovery_final?'transnet_presentation_final.pdf':'transnet_presentation_preview.pdf';
await fs.mkdir(dir,{recursive:true});await fs.mkdir(path.join(build,'renders'),{recursive:true});
const deck=Presentation.create({slideSize:{width:1280,height:720}});
const ink='#10283F',teal='#177E89',orange='#C26829',muted='#526778',gray='#D8E0E6',white='#FFFFFF';
const colors=['#708090','#247BA0','#177E89','#C26829','#10283F'];
const objects=[];
function text(s,value,x,y,w,h,size=22,color=ink,bold=false){
 value=String(value).replaceAll(';',',');
 const o=s.shapes.add({geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});
 o.text=value;o.text.style={fontFamily:'Arial',fontSize:`${size}pt`,color,bold};o.text.insets=0;
 objects.push({slide:deck.slides.items.indexOf(s)+1,text:value,box:[x,y,w,h],font:size});return o;
}
function slide(title,source,notes=''){
 const s=deck.slides.add();s.background.fill=white;
 text(s,title,64,36,1152,82,32,ink,true);
 if(source)text(s,source,64,667,1100,32,11,muted);
 text(s,String(deck.slides.items.length),1188,666,30,28,11,muted);
 s.speakerNotes.text=notes+'\nEvidence: '+source;return s;
}
function para(s,lines,x=70,y=155,w=1120,size=23,gap=100){lines.forEach((line,i)=>text(s,line,x,y+i*gap,w,gap-12,size));}
function table(s,values,x=64,y=155,w=1152,h=390,widths=null,size=18){
 values=values.map(row=>row.map(value=>typeof value==='string'?value.replaceAll(';',','):value));
 const t=s.tables.add({rows:values.length,columns:values[0].length,left:x,top:y,width:w,height:h,values,...(widths?{columnWidths:widths}:{})});
 t.borders.assign({style:'solid',fill:gray,width:.7});
 for(let r=0;r<values.length;r++)for(let c=0;c<values[0].length;c++){
  const cell=t.getCell(r,c);cell.fill=r===0?ink:(r%2?'#F5F8FA':white);
  cell.text.style={fontFamily:'Arial',fontSize:`${size}pt`,color:r===0?white:ink,bold:r===0};
 }
 return t;
}
function chart(s,type,categories,series,x,y,w,h,options={}){
 const c=s.charts.add(type,{position:{left:x,top:y,width:w,height:h},categories,
  series:series.map((v,i)=>({...v,...(type==='scatter'?{xValues:categories.map(Number),line:{fill:colors[i%colors.length],width:2},marker:{symbol:'none'}}:{}),values:v.values.map(n=>Number(n.toFixed(6))),fill:colors[i%colors.length]})),hasLegend:true,
  legend:{position:'bottom',overlay:false,textStyle:{typeface:'Arial',fontSize:16}},
  xAxis:{textStyle:{typeface:'Arial',fontSize:17}},
  yAxis:{min:0,max:100,numberFormatCode:'0',textStyle:{typeface:'Arial',fontSize:17},majorGridlines:{fill:gray,width:.6}},
  chartFill:white,plotAreaFill:white,barOptions:{direction:'column',grouping:'clustered'},
  titleTextStyle:{typeface:'Arial',fontSize:23},...options});
 applyPresentationChartFont(c,{fontFamily:'Arial'});return c;
}
function box(s,label,x,y,w,h,color=ink){const b=s.shapes.add({geometry:'rect',position:{left:x,top:y,width:w,height:h},fill:white,line:{fill:color,width:2}});text(s,label,x+14,y+14,w-28,h-28,20,color,true);return b;}
function arrow(s,a,b,dashed=false,fromSide='right',toSide='left'){
 s.shapes.connect(a,b,{kind:'straight',fromSide,toSide,line:{style:dashed?'dashed':'solid',fill:dashed?orange:teal,width:2.5},tail:{type:'triangle',width:'med',length:'med'}});
}
// 1: 15 seconds
{
 const s=deck.slides.add();s.background.fill=white;
 text(s,'TransNet',70,95,1100,100,50,ink,true);
 text(s,'Transportation network resilience',70,245,1130,85,36,ink,true);
 text(s,'Structural vulnerability, cascades and generalization',74,362,1110,95,25,teal);
 text(s,'Ruomu Zhao and Sujie Yan',74,515,1110,45,22,muted);
 text(s,'18-755 Networks in the Real World, 30 November 2026',74,585,1110,50,20,muted);
 s.speakerNotes.text='Authors from report/milestone1_report.tex. This talk studies three complementary experiments with distinct units. Eight main slides plus one backup.';
}
// 2: 35 seconds
{
 const s=slide('What makes a transport network resilient?','Course: Lectures 4-5, 14-16; project study protocols','Course guide pp.2-3 makes network analysis primary. Lecture15 pp.3-5 distinguishes connectivity from flow-redistribution robustness.');
 text(s,'How do topology and flow redistribution affect the service retained after disruption?',70,145,1120,110,28,ink,true);
 table(s,[['Mechanism','Research question','Evidence'],['Topology','Which failures disconnect traffic?','Airline and Tube attacks'],['Flow redistribution','Can rerouting cause more overloads?','Route-flow cascades'],['Local recovery','Which information helps preserve service?','Matched recovery policies']],64,290,1152,270,[290,510,352],19);
 text(s,'Resilience includes retained connectivity and transport function.',70,598,1120,60,24,teal,true);
}
// 3: 40 seconds
{
 const s=slide('Which nodes fail matters','Source: transfer/structural_results.csv; airline node removal','Components use original-node denominators. Directed OD reachability uses the fixed original OD sample. Random failures average five repeats at positive severities. Targeted removal uses baseline betweenness ranking.');
 for(const [i,attack] of ['random','targeted'].entries())chart(s,'scatter',['0','5','10','20','30'],data.structural_node_curves[attack],65+i*585,145,565,390,{scatterOptions:{style:'line'},title:attack==='random'?'Random node removal':'Centrality-targeted removal',xAxis:{min:0,max:30,majorUnit:10,title:'Removed nodes (%)',textStyle:{typeface:'Arial',fontSize:17}},yAxis:{min:0,max:100,title:'Fraction retained (%)',textStyle:{typeface:'Arial',fontSize:17}}});
 text(s,'At 10% removal: OD reachability is 79% under random damage, 15% under targeted damage.',70,566,1120,78,22,teal,true);
}
// 4: 50 seconds
{
 const s=slide('Flow redistribution can amplify failures','Source: cascade/summary.csv; Lecture 15 flow redistribution','Fixed OD flow equals monthly route flight counts. Route capacities are (1+alpha) times initial flow. Trips are synchronous. All rules use global graph information. Admission prevents overload by rejecting excess flow. Multiple factors do not materially beat capacity-only admission.');
 chart(s,'bar',['Random damage','Targeted damage'],data.cascade_chart,65,140,1150,355,{title:'10% compound damage, capacity headroom 0.2',yAxis:{min:0,max:85,title:'Original flow served (%)',textStyle:{typeface:'Arial',fontSize:17}}});
 text(s,'Random damage: fixed paths 76.14%, shortest paths 2.60%, capacity admission 76.86%',70,522,1120,78,22,teal,true);
 text(s,'Admission leaves excess demand unserved. Targeted damage is dominated by endpoint loss.',70,610,1120,55,19,muted);
}
// 5: method
{
 const s=slide('Seat recovery with training guidance','Sources: conditional_recovery.py; run_conditional_recovery.py','Joint teacher sees the residual full timetable and future requests during training only. Student observes local edges and a remaining-request count, not future OD identities. At deployment the student acts without teacher labels.');
 const labels=['Disrupted\ntimetable','Local\nobservation','Linked\nsuccessors','Student\nQ scores','Flight or\nrejection'];
 const xs=[64,305,546,787,1028],nodes=[];
 labels.forEach((label,i)=>nodes.push(box(s,label,xs[i],332,188,118)));
 for(let i=0;i<4;i++)arrow(s,nodes[i],nodes[i+1]);
 const teacher=box(s,'Joint teacher\ntraining only',766,147,230,112,orange);
 arrow(s,teacher,nodes[3],true,'bottom','top');
 text(s,'Residual seats and remaining requests',435,171,286,72,20,orange);
 text(s,'Preserves which onward options belong to each candidate action',546,488,400,85,20,teal);
 text(s,'Two-hop inputs and feasible actions',64,505,410,75,20,muted);
 text(s,'Teacher labels guide learning. The student makes the deployed decision.',64,600,1152,45,20,ink);
}
// 6: 45 seconds
{
 const s=slide('Frozen cross-network generalization','Source: transfer/summary.csv; 10% attack; four attack settings equally weighted','Frozen cross-network transfer, three seeds. Intact-network prior allowed, remote current failures hidden. The Tube graph has no observed railway capacity.');
 const rows=data.transfer_chart.map(item=>[item.name,...item.values.map(value=>value.toFixed(2)+'%')]);
 table(s,[['Topology-routing method','Airline target\n(source: Tube)','Tube target\n(source: airline)'],...rows],64,150,1152,330,[560,296,296],20);
 text(s,'Tube GNN: 31.50% completion, falling to 7.08% without the map prior',70,525,1120,72,23,teal,true);
 text(s,'Frozen weights, no target retraining. A normal-network map prior remains available.',70,612,1120,50,20,muted);
}
// 7: 50 seconds
{
 const s=slide(data.recovery_final?'Frozen independent-test comparison':'Independent-test comparison pending','Source: complete conditional recovery test only; validation scores excluded','All three seeds and seat fractions retained. Utility is total declared reward per request batch, service is passenger-weighted. Seed SD describes variability, not significance. All baseline rows are retained.');
 table(s,[['Method','Utility\nmean +/- SD','Passengers\nserved','Utility gain','Service gain'],...data.recovery_table],64,150,1152,415,[350,230,180,180,212],16);
 text(s,data.recovery_final?`Validation-frozen primary method: ${data.selected_method}`:'This table fills only after all 2,016 independent-test contexts finish.',70,596,1120,65,21,data.recovery_final?teal:orange,true);
}
// 8: 35 seconds
{
 const s=slide('What the experiments establish','Sources: completed topology/cascade studies and frozen recovery-test gate','Rerouting does not add nodes or edges. Current attack sweeps cover 0-30%, not a full collapse-threshold estimate. No measured physical repair timeline is simulated.');
 text(s,'Failure location determines how much connectivity survives.',70,150,1120,75,27,ink,true);
 text(s,'Capacity-aware admission can contain secondary overloads, with an unserved-flow cost.',70,270,1120,95,25,teal,true);
 text(s,data.recovery_final?(data.recovery_assessment.method_advantage_supported?'The frozen local policy improves mean utility while retaining mean service across all seeds.':'The frozen recovery comparison shows a trade-off or inconsistent gains, reported alongside service.'):'The final test will determine which local recovery design improves utility while retaining service.',70,410,1120,105,24);
 text(s,'Scope: two-topology transfer, proxy capacities, no observed physical-repair timeline',70,575,1120,70,20,muted);
}
// 9: backup, outside the 5-6 minute main sequence
{
 const s=slide('Backup: settings and reproducibility','Sources: fixed configs and protocols; docs/final_presentation_reproduction.txt');
 table(s,[['Study','Fixed settings'],['Topology','2,000 source episodes, 300 adaptation episodes, three seeds'],['Cascade','126 contexts, 504 policy runs, headroom 0.2 / 0.5 / 1.0'],['Recovery','50 request groups, 30 airports, at most 3 flight legs'],['Matched variants','Pooled/joint, linked/joint, linked/local; 1,886 parameters each'],['Recovery split and budget','54 train dates, 3 validation dates, 6 test dates; 1,000 episodes per seed']],64,150,1152,350,[340,812],18);
 text(s,'Rebuild: python scripts/refresh_final_presentation.py',70,535,1120,50,20);
 text(s,'AI supported coding, analysis and drafting. Authors verify claims and citations.',70,600,1120,55,19,muted);
}

const noteFile=await fs.readFile(path.join(dir,'speaker_notes.txt'),'utf8');
const sections=noteFile.split(/\n(?=\d+\. )/);
for(let i=1;i<sections.length;i++){
 const match=sections[i].match(/^(\d+)\. /);if(!match)continue;
 const index=Number(match[1])-1;if(index>=deck.slides.items.length)continue;
 let note=sections[i];
 if(data.recovery_final&&index===7)note='8. Conclusions (35 seconds)\nFailure location determines connectivity loss. Redistribution can cause additional overloads. The validation-frozen primary method is '+data.selected_method+'. '+(data.recovery_assessment.method_advantage_supported?'Across the declared independent-test conditions, every seed improves mean utility without lower mean service.':'The frozen test shows a trade-off or inconsistent gains, so we report utility and passenger service together.')+' Capacities remain proxies and no observed physical-repair timeline is modeled.';
 if(data.recovery_final&&index===6)note='7. Frozen recovery comparison (50 seconds)\nThese are complete independent-test results. The primary method was frozen from validation utility before testing. All methods and declared seat fractions remain included. Read the utility, service and paired gains together. A utility gain with lower passenger service is a trade-off. Seed SD describes variability, not statistical significance.';
 deck.slides.items[index].speakerNotes.text=note+'\n\n'+deck.slides.items[index].speakerNotes.text;
}

await fs.writeFile(path.join(build,'text_geometry.json'),JSON.stringify(objects,null,2));
const draft=path.join(build,'candidate.pptx');
await (await PresentationFile.exportPptx(deck)).save(draft);
console.log('Draft exported with',deck.slides.items.length,'slides');
for(let i=0;i<deck.slides.items.length;i++){
 const png=await deck.export({slide:deck.slides.items[i],format:'png',scale:1});
 await fs.writeFile(path.join(build,'renders',`slide-${String(i+1).padStart(2,'0')}.png`),new Uint8Array(await png.arrayBuffer()));
}
console.log('All slides rendered');

const pdf=await deck.export({format:'pdf'});
await fs.writeFile(path.join(dir,pdfName),new Uint8Array(await pdf.arrayBuffer()));
await fs.mkdir(path.join(dir,'method'),{recursive:true});
const methodPdf=await deck.export({slide:deck.slides.items[4],format:'pdf'});
await fs.writeFile(path.join(dir,'method/method_diagram.pdf'),new Uint8Array(await methodPdf.arrayBuffer()));
await fs.copyFile(path.join(build,'renders/slide-05.png'),path.join(dir,'method/method_diagram.png'));

const methodLabels=[['Disrupted','timetable'],['Local','observation'],['Linked','successors'],['Student','Q scores'],['Flight or','rejection']];
const methodXs=[64,305,546,787,1028];
const esc=value=>String(value).replaceAll('&','&amp;').replaceAll('<','&lt;');
let svg=`<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="720" viewBox="0 0 1280 720"><title>Seat recovery with training guidance</title><desc>Local student acts without the global teacher at deployment. A training-only joint teacher guides student Q scores.</desc><defs><marker id="a" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8Z" fill="#177E89"/></marker><marker id="b" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8Z" fill="#C26829"/></marker></defs><rect width="1280" height="720" fill="white"/><g font-family="Arial" fill="#10283F"><text x="64" y="80" font-size="43" font-weight="bold">Seat recovery with training guidance</text>`;
methodLabels.forEach((lines,i)=>{svg+=`<rect x="${methodXs[i]}" y="332" width="188" height="118" fill="white" stroke="#10283F" stroke-width="2"/>`;lines.forEach((line,j)=>svg+=`<text x="${methodXs[i]+14}" y="${370+j*34}" font-size="27" font-weight="bold">${esc(line)}</text>`);if(i<4)svg+=`<path d="M${methodXs[i]+188} 391 H${methodXs[i+1]-5}" stroke="#177E89" stroke-width="2.5" marker-end="url(#a)"/>`;});
svg+='<rect x="766" y="147" width="230" height="112" fill="white" stroke="#C26829" stroke-width="2"/><text x="780" y="188" font-size="27" font-weight="bold" fill="#C26829">Joint teacher</text><text x="780" y="222" font-size="27" font-weight="bold" fill="#C26829">training only</text><path d="M881 259 V326" stroke="#C26829" stroke-width="2.5" stroke-dasharray="9 7" marker-end="url(#b)"/><text x="435" y="195" font-size="26" fill="#C26829">Residual seats and</text><text x="435" y="229" font-size="26" fill="#C26829">remaining requests</text><text x="64" y="535" font-size="26">Two-hop inputs and feasible actions</text><text x="546" y="505" font-size="26" fill="#177E89">Each action retains its own</text><text x="546" y="540" font-size="26" fill="#177E89">onward options</text><text x="64" y="630" font-size="26">Teacher labels guide training. The deployed student acts without the teacher.</text></g></svg>';
await fs.writeFile(path.join(dir,'method/method_diagram.svg'),svg);
await fs.writeFile(path.join(dir,'method/method_diagram.mmd'),`flowchart LR\n  A[Disrupted timetable] --> B[Local two-hop observation]\n  B --> C[Candidate and its own successors]\n  C --> D[Student Q scores]\n  D --> E[Feasible flight or rejection]\n  T[Residual joint teacher: training only] -. teacher labels .-> D\n`);


// Every refresh writes a fresh final file, then atomically updates the stable draft path.
const version=Date.now();await fs.mkdir(path.join(build,'finalized'),{recursive:true});const final=path.join(build,'finalized',`transnet_draft_${version}.pptx`);
const receipt=await finalizePresentation({workspaceDir:root,candidatePath:draft,finalPath:final,
 pythonExecutable:runtime.python,
 integrityValidatorPath:path.join(runtime.skill_dir,'container_tools/inspect_presentation_package_integrity.py'),
 layoutValidatorPath:path.join(runtime.skill_dir,'container_tools/inspect_presentation_layout_geometry.py'),
 explicitTotalSlideCount:9,requiredNativeTableOwnerSlides:[2,6,7,9],
 requiredNativeChartOwnerSlides:[3,4],materializeLiteralChartWorkbooks:true,
 layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-heading-fit',...[2,6,7,9].flatMap(n=>['--require-native-table-slide',String(n)])],
 fontPolicy:{basis:'design',families:['Arial']},verifyArtifactToolImport:true,
 receiptPath:path.join(build,`validation-${version}.json`)});
await fs.copyFile(final,path.join(dir,pptxName));
await fs.writeFile(path.join(dir,'build_receipt.json'),JSON.stringify({file:pptxName,slides:9,recovery_final:data.recovery_final,version,validation:receipt},null,2));
console.log('Final draft:',path.join(dir,pptxName));
