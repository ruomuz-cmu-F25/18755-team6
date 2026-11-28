import fs from 'node:fs/promises';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
const root=process.cwd();
const runtime=JSON.parse(await fs.readFile(path.join(root,'.codex-build/final_presentation/runtime.json'),'utf8'));
process.env.RUNTIME_NODE_MODULES=runtime.node_modules;
const {Presentation,PresentationFile}=await import(pathToFileURL(path.join(runtime.node_modules,'@oai/artifact-tool/dist/artifact_tool.mjs')).href);
const {finalizePresentation,applyPresentationChartFont}=await import(pathToFileURL(path.join(runtime.skill_dir,'container_tools/artifact_tool_utils.mjs')).href);
const arg=name=>{const i=process.argv.indexOf(name);return i<0?undefined:process.argv[i+1];};
const data=JSON.parse(await fs.readFile(path.resolve(arg('--evidence')??path.join(root,'deliverables/three_domain_results/presentation/evidence.json')),'utf8'));
const dir=path.resolve(arg('--output')??path.join(root,'deliverables/three_domain_results/presentation'));
const build=path.resolve(arg('--build-dir')??path.join(root,'.codex-build/three_domain_presentation'));
const pptxName=data.synthetic_fixture?'layout_fixture.pptx':'transnet_three_domain_final.pptx';
const pdfName=data.synthetic_fixture?'layout_fixture.pdf':'transnet_three_domain_final.pdf';
if(data.synthetic_fixture&&!dir.startsWith(path.join(root,'.codex-build')+path.sep))throw new Error('Synthetic layout evidence stays in the private build directory');
if(!data.complete)throw new Error('Completed evidence is required');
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
 if(data.synthetic_fixture)text(s,'SYNTHETIC LAYOUT CHECK',840,8,370,24,11,orange,true);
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
// Eight main slides and one backup. All figures bind to completed tables.
{
 const s=deck.slides.add();s.background.fill=white;
 text(s,'TransNet',70,95,1100,100,50,ink,true);
 text(s,'Local recovery across transport networks',70,245,1130,105,35,ink,true);
 text(s,'Airlines, TfL Tube and freight shipping',74,370,1110,70,25,teal);
 text(s,'Ruomu Zhao and Sujie Yan',74,515,1110,45,22,muted);
 text(s,'18-755 Networks in the Real World, 30 November 2026',74,585,1110,50,20,muted);
 if(data.synthetic_fixture)text(s,'SYNTHETIC LAYOUT CHECK',74,650,900,30,17,orange,true);
}
{
 const s=slide('Networks, motivation and prior work','Sources: observed airline/TfL graphs and Xu et al. GLSN 2018',
  'Course Lectures 4-5 and 14-16. Freight edges connect ports sharing a liner service. They are not consecutive-port voyage records. Source repository: https://github.com/Network-Maritime-Complexity/GLSN-efficiency-vulnerability . All common-task capacities and delays are simulated normalized flow units.');
 text(s,'Can a local recovery policy preserve transport function on another network?',70,140,1120,90,27,ink,true);
 table(s,data.dataset_table,64,250,1152,255,[270,460,422],18);
 text(s,'Prior work: Albert et al. (2000), attacks; Motter and Lai (2002), overload cascades.',70,535,1120,48,18,ink);
 text(s,'We test local recovery across three observed transport topologies.',70,584,1120,42,20,teal,true);
 text(s,'Shared-task capacities, background loads and delays are simulated.',70,628,1120,30,16,muted);
}
{
 const s=slide('Connectivity after node failures','Source: complete three-domain structural results, 10% node removal',
  'Largest weak components use the original node count. OD reachability uses 200 fixed held-out pairs per network, including failed endpoints. Random failures average five realizations. Targeted damage uses nominal betweenness rankings. Full curves and AUC cover 0 to 30 percent attacks.');
 chart(s,'bar',['Airline','TfL Tube','Freight'],data.structural_chart,64,145,1152,390,
  {title:'Components and reachable OD pairs',yAxis:{min:0,max:100,title:'Fraction retained (%)',textStyle:{typeface:'Arial',fontSize:17}}});
 text(s,'Component size and reachable OD pairs capture different effects of damage.',70,565,1120,65,24,teal,true);
}
{
 const s=slide('Rerouting and secondary overloads','Source: completed airline cascade study, 126 contexts and 504 simulations',
  'Original route flight-count demand stays fixed. Capacity equals (1+alpha) times original route flow. Overloaded routes trip synchronously. All four routing rules observe the global graph. Capacity admission controls overload by refusing excess traffic. These are heuristic cascade results.');
 chart(s,'bar',['Random damage','Targeted damage'],data.cascade_chart,65,140,1150,355,
  {title:'10% compound damage, capacity headroom 0.2',yAxis:{min:0,max:85,title:'Original flow served (%)',textStyle:{typeface:'Arial',fontSize:17}}});
 text(s,'Random damage: fixed paths 76.14%, shortest paths 2.60%, capacity admission 76.86%',70,522,1120,78,22,teal,true);
 text(s,'Admission leaves some flow unserved. Targeted damage is dominated by endpoint loss.',70,610,1120,50,19,muted);
}
{
 const s=slide('A shared local capacity decision','Source: unified-capacity schema and frozen training protocol',
  'Each candidate has six identity-free values. Thirty numeric inputs combine candidate features, first-hop summaries and its own visible successors. The 24-hidden-unit ReLU Q MLP has 769 parameters. Source teacher cross-entropy guides online Q learning. The teacher sees the current residual graph, not future request identities.');
 const labels=['Failures and\ncapacity left','Local\ncandidates','Own visible\nsuccessors','Shared\nQ MLP','Reserve or\nreject'];
 const xs=[64,305,546,787,1028],nodes=[];
 labels.forEach((label,i)=>nodes.push(box(s,label,xs[i],332,188,118)));
 for(let i=0;i<4;i++)arrow(s,nodes[i],nodes[i+1]);
 const teacher=box(s,'Global teacher\nsource training',766,147,230,112,orange);
 arrow(s,teacher,nodes[3],true,'bottom','top');
 text(s,'Capacity left, load, delay, cost, availability and destination progress',64,505,1152,70,21,teal);
 text(s,'Successful plans consume capacity across the batch. Rejected plans release reservations.',64,600,1152,58,19,muted);
}
{
 const s=slide('Frozen generalization across three networks','Source: complete topology and shared-capacity test matrices, three seeds',
  'Rows identify the training source and columns the test target. Diagonal entries use held-out ODs in the source network. Off-diagonal entries freeze source weights with no target updates. The topology and capacity tasks use separate policy checkpoints. Values average attack conditions equally after averaging random repetitions.');
 text(s,'Topology routing',64,140,555,50,24,ink,true);
 text(s,'Shared capacity task',658,140,555,50,24,ink,true);
 table(s,data.topology_matrix,64,210,555,300,[165,130,130,130],17);
 table(s,data.capacity_matrix,658,210,555,300,[165,130,130,130],17);
 text(s,'10% attacks in both tables. Capacity task: 50% initially remaining capacity.',70,550,1120,60,20,teal);
 text(s,'Each task uses its own frozen policy and a nominal target map. Capacities are simulated.',70,612,1120,48,18,muted);
}
{
 const s=slide('Applications: transport decisions after disruption','Sources: frozen transfer tests and separate airline timetable experiment',
  'Applications are decision-support scenarios. Tube and freight operations are not validated deployments. Their common capacities and background loads are simulated; freight links represent shared liner services. Operational deployment requires measured capacity and network-specific constraints.');
 text(s,'Reuse local decision rules when the transport network changes.',70,140,1120,70,27,ink,true);
 table(s,[['Network','Potential application','What our experiments measure'],
  ['Airline','Passenger rerouting after cancellations','Seat feasibility, service and utility'],
  ['TfL Tube','Scenario analysis for disrupted stations','Reachable OD pairs and simulated flow served'],
  ['Freight','Alternative port-service connections','Service connectivity and simulated flow served']],64,245,1152,290,[210,430,512],18);
 text(s,'Use: assess vulnerabilities and compare feasible rerouting options.',70,570,1120,48,22,teal,true);
 text(s,'Deployment needs measured capacities, operating constraints and prospective validation.',70,625,1120,32,17,muted);
}
{
 const s=slide('Findings, lessons and next steps','Sources: complete matched comparisons and source protocols',
  'All six transfer directions, severities and capacity pressures remain reported. Mean comparisons and seed variation are descriptive. Current attack curves cover 0-30 percent, not a measured full collapse threshold. Freight service links, simulated capacity and normalized flow units limit operational interpretations.');
 text(s,data.transfer_callout,70,135,1120,85,23,ink,true);
 text(s,data.capacity_comparison,70,241,1120,70,23,teal,true);
 text(s,data.operational_callout,70,332,1120,85,22,ink);
 text(s,'Lesson: report structural damage, service and routing utility together.',70,449,1120,60,20,ink);
 text(s,'Next: measured spare capacity and a coupled learning-and-cascade environment.',70,523,1120,60,20,teal);
 text(s,'Scope: simulated common-task capacity; no observed repair timeline.',70,601,1120,40,17,muted);
}
{
 const s=slide('Backup: independent airline timetable test','Source: all 2,016 frozen independent-test contexts',
  'The timetable experiment is separate from the common normalized-capacity task. Utility is accumulated declared reward over the request batch. Service is passenger-weighted. The primary method is fixed by validation utility before testing. Three seeds and all declared seat fractions remain included. Source splits use 54 training dates, 3 validation dates and 6 test dates.');
 table(s,[['Method','Utility\nmean +/- SD','Passengers\nserved','Utility gain','Service gain'],...data.recovery_table],64,150,1152,415,[350,230,180,180,212],16);
 text(s,`Validation-frozen primary method: ${data.selected_method}`,70,588,1120,46,20,teal);
 text(s,'AI supported coding, analysis and drafting. Authors are responsible for verification.',70,636,1120,28,17,muted);
}
const notes=JSON.parse(await fs.readFile(path.join(dir,'speaker_notes.json'),'utf8'));
for(let i=0;i<deck.slides.items.length;i++){
 deck.slides.items[i].speakerNotes.text=notes[i]+'\n\n'+deck.slides.items[i].speakerNotes.text;
}
await fs.writeFile(path.join(build,'text_geometry.json'),JSON.stringify(objects,null,2));
const draft=path.join(build,'candidate.pptx');
await (await PresentationFile.exportPptx(deck)).save(draft);
for(let i=0;i<deck.slides.items.length;i++){
 const png=await deck.export({slide:deck.slides.items[i],format:'png',scale:1});
 await fs.writeFile(path.join(build,'renders',`slide-${String(i+1).padStart(2,'0')}.png`),new Uint8Array(await png.arrayBuffer()));
}
const pdf=await deck.export({format:'pdf'});
await fs.writeFile(path.join(build,'candidate.pdf'),new Uint8Array(await pdf.arrayBuffer()));
const version=Date.now();await fs.mkdir(path.join(build,'finalized'),{recursive:true});
const final=path.join(build,'finalized',`transnet_three_domain_${version}.pptx`);
const receipt=await finalizePresentation({workspaceDir:root,candidatePath:draft,finalPath:final,
 pythonExecutable:runtime.python,
 integrityValidatorPath:path.join(runtime.skill_dir,'container_tools/inspect_presentation_package_integrity.py'),
 layoutValidatorPath:path.join(runtime.skill_dir,'container_tools/inspect_presentation_layout_geometry.py'),
 explicitTotalSlideCount:9,requiredNativeTableOwnerSlides:[2,6,7,9],requiredNativeChartOwnerSlides:[3,4],
 materializeLiteralChartWorkbooks:true,
 layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-heading-fit',...[2,6,7,9].flatMap(n=>['--require-native-table-slide',String(n)])],
 fontPolicy:{basis:'design',families:['Arial']},verifyArtifactToolImport:true,
 receiptPath:path.join(build,`validation-${version}.json`)});
await fs.copyFile(final,path.join(dir,pptxName));
await fs.copyFile(path.join(build,'candidate.pdf'),path.join(dir,pdfName));
await fs.writeFile(path.join(dir,'build_receipt.json'),JSON.stringify({slides:9,synthetic_fixture:data.synthetic_fixture,
 source_sha256:data.source_sha256,validation:receipt},null,2));
console.log('Built nine-slide three-domain presentation:',path.join(dir,pptxName));
