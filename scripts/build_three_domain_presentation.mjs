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
const pptxName=data.synthetic_fixture?'layout_fixture.pptx':'transnet_proposal_applications_v3.pptx';
const pdfName=data.synthetic_fixture?'layout_fixture.pdf':'transnet_proposal_applications_v3.pdf';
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
// Eight main slides and one backup. All results use the completed, sealed tests.
{
 const s=deck.slides.add();s.background.fill=white;
 text(s,'TransNet',70,78,1120,90,49,ink,true);
 text(s,'Can local recovery strategies generalize\nacross transportation networks?',70,214,1140,180,36,ink,true);
 text(s,'Airline  /  London Tube  /  Freight shipping',74,432,1100,55,26,teal);
 text(s,'Ruomu Zhao and Sujie Yan',74,550,1100,40,22,muted);
 text(s,'18-755 Networks in the Real World  |  Milestone 2  |  30 November 2026',74,610,1120,35,18,muted);
 if(data.synthetic_fixture)text(s,'SYNTHETIC LAYOUT CHECK',74,665,900,25,16,orange,true);
}
{
 const s=slide('The goal: reuse recovery decisions on a new network','Sources: BTS, TfL and Xu et al. GLSN 2018. Proposal: TransNet.',
 'Freight links connect ports sharing a liner service, not consecutive voyage legs. UNCTAD access was unavailable, so GLSN supplies the freight topology. Capacity, background load and delay in the common task are simulated. The original proposal asks for transfer across transport networks.');
 text(s,'After a disruption, which alternative connection should carry the next trip?',70,139,1120,80,27,ink,true);
 table(s,data.dataset_table,64,231,1152,240,[265,460,427],18);
 text(s,'Prior work: Albert et al. (2000), attack tolerance; Motter and Lai (2002), cascades.',70,505,1120,55,18,ink);
 text(s,'Tasks: assess disruption, learn local recovery, test cross-network generalization.',70,584,1120,70,23,teal,true);
}
{
 const s=slide('Resilience requires reachable trips and feasible rerouting','Sources: structural tests and airline flow-overload cascade experiment.',
 'Left: 10% node removal, betweenness-targeted versus five random realizations. OD denominator includes failed endpoints. Right: airline random compound 10% damage and headroom alpha=0.2, global heuristic rerouting. These are different experiments. Shortest paths can concentrate flow on scarce capacity, causing secondary trips. This mechanism is demonstrated in the simulation, not an observed physical cascade.');
 text(s,'Structural damage',64,137,550,45,25,ink,true);
 text(s,'Secondary overloads',665,137,550,45,25,ink,true);
 chart(s,'bar',['Airline','Tube','Freight'],data.structural_chart.slice(1),64,200,550,310,
 {title:'10% node failure',legend:{position:'bottom',textStyle:{typeface:'Arial',fontSize:14}},yAxis:{min:0,max:100,title:'OD pairs reachable (%)',textStyle:{typeface:'Arial',fontSize:15}}});
 chart(s,'bar',['Fixed','Shortest','Admit'],[{name:'Original flow served',values:[data.cascade_chart[0].values[0],data.cascade_chart[1].values[0],data.cascade_chart[2].values[0]]}],665,200,550,310,
 {title:'Airline: 10% random compound damage',hasLegend:false,yAxis:{min:0,max:100,title:'Original flow served (%)',textStyle:{typeface:'Arial',fontSize:15}}});
 text(s,'Tube: targeted OD reachability 11.0%\nversus 39.9% under random failures.',70,539,542,90,22,teal,true);
 text(s,'Shortest rerouting: 2.60% flow served.\nCapacity admission: 76.86%.',671,539,535,90,22,teal,true);
}
{
 const s=slide('Train on one network, freeze, deploy on another','Source: frozen topology and shared-capacity protocols. Separate policies for the two tasks.',
 'Topology students learn local hop decisions with a BFS shortest-hop source expert. Common-capacity students use Q learning and source guidance from feasible weighted Dijkstra paths. Candidate-specific normalized features have no node identities or domain labels. The nominal target graph is available as a map prior, while remote live failures are hidden. Frozen transfer uses no target outcome labels, fine-tuning or weight updates.');
 const a=box(s,'SOURCE NETWORK\nTrain + validate\nRL with teacher guidance',64,193,350,155);
 const b=box(s,'FREEZE POLICY\nSame inputs\nSame weights',466,193,330,155,teal);
 const c=box(s,'UNSEEN TARGET\nLocal decisions\nNo target training',848,193,368,155);
 arrow(s,a,b);arrow(s,b,c);
 text(s,'Local inputs: available neighbors, destination progress and visible route conditions.',70,402,1120,72,24,ink);
 text(s,'Capacity task also uses residual capacity, load, delay and cost.',70,487,1120,58,22,teal);
 text(s,'Assumption: the nominal target map is available; remote live failures are hidden.',70,569,1120,64,21,muted);
}
{
 const s=slide('Frozen topology policies remain useful across networks','Source: completed topology grid, 3 seeds. Service = completed OD requests / all requests.',
 'Rows train, columns test. Diagonal is held-out source ODs. All six off-diagonal transfers freeze weights. At 10% damage we average node/edge and random/targeted conditions equally after averaging random repeats. Static-route baselines: Airline 44.775%, Tube 19.900%, Freight 40.850%. Service depends on target topology and failed endpoints, so cross-column comparisons are not a ranking of policy quality.');
 const t=table(s,data.topology_matrix,64,155,735,364,[225,170,170,170],22);
 for(let r=1;r<=3;r++)for(let c=1;c<=3;c++){
  t.getCell(r,c).fill=r===c?'#EEF0F2':'#DDF0EC';t.getCell(r,c).text.style={fontFamily:'Arial',fontSize:'22pt',color:ink,bold:r!==c};
 }
 text(s,'Airline to Tube',847,163,370,45,23,ink,true);
 text(s,`${data.topology_matrix[1][2]} frozen\n${data.topology_matrix[2][2]} Tube-trained`,847,221,370,95,27,teal,true);
 text(s,'Airline to Freight',847,351,370,45,23,ink,true);
 text(s,`${data.topology_matrix[1][3]} frozen\n${data.topology_matrix[4][3]} two-hop rule`,847,409,370,95,27,teal,true);
 text(s,'Shaded cells: six transfers with no target updates. All results: 10% attacks.',70,554,1120,48,20,teal);
 text(s,'A source-trained policy restores routes in a different network without target retraining.',70,613,1120,45,20,ink);
}
{
 const s=slide('What generalization provides after a disruption','Source: representative frozen topology transfers, 10% attacks. All directions are on slide 5.',
 'These representative directions illustrate cross-domain reuse, not a best-method selection. Airline source is reused for both Tube and freight. Freight-to-airline shows reverse reuse. The fixed-route and learned service rates use the same target evaluation conditions. All six directions and the two-hop comparator remain on the preceding slide. Application scenarios are illustrative; these percentages are simulation outcomes, not measured field improvements.');
 const resultTable=table(s,[['Transfer direction','Frozen service','Comparison'],
 ['Airline to Tube',data.topology_matrix[1][2],`Tube-trained: ${data.topology_matrix[2][2]}\nFixed routes: 19.9%`],
 ['Airline to Freight',data.topology_matrix[1][3],'Fixed routes: 40.9%'],
 ['Freight to Airline',data.topology_matrix[3][1],'Fixed routes: 44.8%']],64,158,1152,297,[330,270,552],21);
 for(let row=1;row<=3;row++)resultTable.getCell(row,1).text.style={fontFamily:'Arial',fontSize:'24pt',color:teal,bold:true};
 text(s,'One Airline-trained policy supports recovery on both Tube and freight graphs.',70,488,1120,75,25,teal,true);
 text(s,'Practical value: reuse local route-selection rules when the transport network changes.',70,583,1120,70,23,ink);
}
{
 const s=slide('Applications: rebooking and alternative freight corridors','Airline result: independent timetable test. Freight corridor and new-airline tests: proposed extensions.',
 'Illustrative scenario, not a statement about a current strait closure or actual prices. A restricted passage and higher quoted sea rates motivate comparing feasible routes. Sea-rail-sea is a candidate, not necessarily cheaper: include terminal handling, border/customs delays, capacity, schedules and mode compatibility. Current transport graphs are evaluated separately; there are no implemented port-rail interchange edges. Airline A1-to-unseen-A2 testing is proposed, not the already tested held-out dates or OD pairs. Operational utility improvement belongs to the separate airline test.');
 text(s,data.operational_callout,70,139,1120,85,24,teal,true);
 text(s,'Airline: transfer within a mode',64,249,440,55,24,ink,true);
 text(s,'Use: compare feasible rebooking options after cancellations.',64,329,430,91,22,ink);
 text(s,'Next test: Airline A1 to unseen A2, using the same local decision features.',64,453,430,115,22,teal);
 text(s,'Freight: Asia-Europe shipment',550,249,666,55,24,ink,true);
 text(s,'Scenario: a strait is restricted and sea quotes rise.',550,313,666,58,20,muted);
 const original=box(s,'All-sea route: reprice / reroute',550,385,666,77,orange);
 const sea1=box(s,'Sea leg',550,490,166,70),rail=box(s,'Rail leg',799,490,166,70),sea2=box(s,'Sea leg',1048,490,166,70);
 arrow(s,sea1,rail);arrow(s,rail,sea2);
 text(s,'Compare total charges, handling, delay and available capacity.',550,585,666,66,21,teal,true);
}
{
 const s=slide('Conclusion and extensions: learning common decision patterns','Contributions follow the division recorded in the Milestone 1 report.',
 'Frozen topology reuse is demonstrated across the three networks. The shared-feature design aims to learn reusable decisions, but individual learned mechanisms are not causally identified. Main topology/capacity transfer has not clearly surpassed the strong two-hop heuristic. Future multi-network training must hold out entire networks and avoid target leakage. Demand-aware planning could value scarce capacity across requests. A learned residual on heuristic scores is inspired by hybrid control/learning, not an implemented or proven improvement here. Inspiration: Johannink et al., https://arxiv.org/abs/1812.03201 ; Khalil et al., https://proceedings.neurips.cc/paper_files/paper/2017/hash/d9896106ca98d3d05b8cbdf4fd8b13a1-Abstract.html .');
 text(s,'Result: frozen local routing transfers across airline, Tube and freight.',70,137,1120,70,26,teal,true);
 text(s,'Lesson: shared local features support reuse across different network structures.',70,223,1120,65,22,ink);
 text(s,'Limitation: transfer does not clearly outperform strong local heuristics.',70,302,1120,57,21,muted);
 text(s,'Extensions: train across networks; coordinate demand across requests; learn corrections to heuristic decisions.',70,373,1120,91,23,ink);
 text(s,'Ruomu Zhao: network construction, structural resilience, visualization.\nSujie Yan: recovery environment, teacher-student learning, evaluation.\nTogether: interpreting results and preparing the presentation.',70,512,1120,132,20,muted);
}
{
 const s=slide('Backup: full capacity transfer results and next steps','Source: complete common-capacity tests. 10% attacks, 50% initially remaining capacity.',
 'All seeds and directions retained. Fixed guided_two_hop method, three seeds, four attack conditions equally weighted. Airline-to-freight seed service is 69.375%, 68.203125%, 0%. Rail source is zero even in-domain, so weak source learning and transfer loss cannot be separated by these scores. At this setting the method exceeds two-hop service in zero of six directions. Airline operational utility +5.1%, service -0.02pp belongs to a separate timetable experiment. AI supported coding, analysis and drafting; authors verify results.');
 table(s,data.capacity_matrix,64,145,1152,310,[330,274,274,274],22);
 text(s,'Freight to Airline: 27.6% service versus 28.6% for the two-hop rule.',70,486,1120,60,23,teal);
 text(s,'Next: stabilize source learning, validate measured capacities, then couple cascade dynamics.',70,557,1120,68,22,ink);
 text(s,'Seed detail: Airline to Freight 69.4%, 68.2%, 0.0%. Rail source also scores 0% in-domain.',70,634,1120,30,16,muted);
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
 explicitTotalSlideCount:9,requiredNativeTableOwnerSlides:[2,5,6,9],requiredNativeChartOwnerSlides:[3],
 materializeLiteralChartWorkbooks:true,
 layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-heading-fit',...[2,5,6,9].flatMap(n=>['--require-native-table-slide',String(n)])],
 fontPolicy:{basis:'design',families:['Arial']},verifyArtifactToolImport:true,
 receiptPath:path.join(build,`validation-${version}.json`)});
await fs.copyFile(final,path.join(dir,pptxName));
await fs.copyFile(path.join(build,'candidate.pdf'),path.join(dir,pdfName));
await fs.writeFile(path.join(dir,'build_receipt.json'),JSON.stringify({slides:9,synthetic_fixture:data.synthetic_fixture,
 source_sha256:data.source_sha256,validation:receipt},null,2));
console.log('Built nine-slide three-domain presentation:',path.join(dir,pptxName));
