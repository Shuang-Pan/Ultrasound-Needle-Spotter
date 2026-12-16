const $=s=>document.getElementById(s),M=Mediabunny,W=256,H=192,N=W*H,T=__TEMP__,screenEl=$('screen'),ctx=screenEl.getContext('2d'),src=document.createElement('canvas'),dc=src.getContext('2d',{willReadFrequently:true}),heat=document.createElement('canvas');heat.width=W;heat.height=H;const hc=heat.getContext('2d'),pixels=hc.createImageData(W,H);
let session,file,busy=false,cancel=false,cols,rows,prevKey,urls=[];
const say=s=>$('status').textContent=s, unpack=s=>fflate.gunzipSync(Uint8Array.from(atob(s),c=>c.charCodeAt(0)));
async function init(){
 ort.env.wasm.numThreads=1;ort.env.wasm.proxy=false;
 ort.env.wasm.wasmPaths={mjs:URL.createObjectURL(new Blob([unpack('__MODULE__')],{type:'text/javascript'}))};
 ort.env.wasm.wasmBinary=unpack('__WASM__');
 session=await ort.InferenceSession.create(unpack('__MODEL__'),{executionProviders:['wasm']});
 say('');$('start').disabled=!file;if(file)run()
}
function clear(){$('charts').replaceChildren();$('results').hidden=true;$('file').value='';showMetrics=null;$('summary').textContent="";$('metrics').textContent=""; $('movie').pause();$('movie').removeAttribute('src');$('movie').hidden=true;screenEl.hidden=false;$('stage').hidden=true;urls.forEach(u=>URL.revokeObjectURL(u));urls=[];for(const k of ['csv','save'])$(k).hidden=true;$('stats').textContent=$('hint').textContent='';$('bar').value=0 }
function choose(f){if(!f||busy)return;clear();file=f;$('name').textContent=f.name;$('start').disabled=!session;if(session)run()}
$('file').onchange=e=>choose(e.target.files[0]);document.ondragover=e=>{e.preventDefault();$('drop').classList.add('over')};document.ondragleave=e=>{if(!e.relatedTarget)$('drop').classList.remove('over')};document.ondrop=e=>{$('drop').classList.remove('over');e.preventDefault();choose(e.dataTransfer.files[0])};
$('stop').onclick=()=>{cancel=true;say('Stopping…')};
function axis(n,m){let s=n/m;return Array.from({length:m},(_,i)=>{let a=i*s,b=(i+1)*s,R=[];for(let j=Math.floor(a);j<Math.min(n,Math.ceil(b));j++)R.push([j,Math.fround((Math.min(j+1,b)-Math.max(j,a))/s)]);return R})}
function resize(w,h){
 if(prevKey!==w+'x'+h){cols=axis(w,W);rows=axis(h,H);prevKey=w+'x'+h}
 const d=dc.getImageData(0,0,w,h).data,tmp=new Float32Array(h*W),out=new Float32Array(N);
 for(let y=0;y<h;y++)for(let x=0;x<W;x++){let s=0;for(const [j,v] of cols[x]){let i=4*(y*w+j);s=Math.fround(s+Math.fround(v*((4899*d[i]+9617*d[i+1]+1868*d[i+2]+8192)>>14)))}tmp[y*W+x]=s}
 for(let y=0;y<H;y++)for(let x=0;x<W;x++){let s=0;for(const [j,v] of rows[y])s=Math.fround(s+Math.fround(tmp[j*W+x]*v));out[y*W+x]=Math.round(s)/255}
 return out
}
async function predict(buf){
 const r=await session.run({frames:new ort.Tensor('float32',buf,[1,10,H,W])}),v=r.views.data,k=+(v[1]>v[0]),m=r.maps.data.subarray(k*N,(k+1)*N);
 let b=0;for(let i=1;i<N;i++)if(m[i]>m[b])b=i;
 let x=0,y=0,z=0,p=0,total=0;
 for(let j=Math.max(0,(b>>8)-1);j<=Math.min(H-1,(b>>8)+1);j++)for(let i=Math.max(0,b%W-1);i<=Math.min(W-1,b%W+1);i++){let a=Math.exp(m[j*W+i]-m[b]);x+=(i+.5)*a;y+=(j+.5)*a;z+=a}
 x/=z;y/=z;
 for(let i=0;i<N;i++){let a=Math.exp((m[i]-m[b])/T);total+=a;if(((i%W+.5-x)*src.width/18.75/W)**2+(((i>>8)+.5-y)*src.height/18.75/H)**2<=1)p+=a;
 let t=Math.pow(a,.36),d=pixels.data;d[i*4]=12+243*Math.min(1,t*2);d[i*4+1]=19+220*t*t;d[i*4+2]=41+160*Math.sin(t*Math.PI);d[i*4+3]=255}
 hc.putImageData(pixels,0,0);return {x:x/W,y:y/H,k,view:1/(1+Math.exp(-Math.abs(v[1]-v[0]))),mass:p/total}
}
function truth(blobs){
 const matches=Object.keys(blobs).filter(k=>/(^|\/)needle_position\.csv$/i.test(k))
 if(!matches.length)return null
 if(matches.length!==1)throw Error('Use one needle_position.csv per ZIP.')
 const parts=line=>line.split(',').map(v=>v.trim().replace(/^"|"$/g,''))
 const [header,...data]=new TextDecoder().decode(blobs[matches[0]]).trim().split(/\r?\n/).filter(l=>l.trim()).map(parts)
 const prefix=header.includes('tip_px_col')?'tip':'centre',map=new Map()
 for(const row of data){
  const get=k=>row[header.indexOf(k)]||'',num=k=>get(k)===''?NaN:Number(get(k))
  const key=get('key').split('/').pop().replace(/\.png$/i,''),x=num(prefix+'_px_col'),y=num(prefix+'_px_row'),frame=num('frame')
  if(!key||map.has(key)||![x,y,frame].every(Number.isFinite))throw Error('Invalid or duplicate ground truth in needle_position.csv.')
  map.set(key,{x,y,l:num(prefix+"_lateral_mm"),d:num(prefix+"_depth_mm"),frame,target:prefix,sim:num('sim_time_s')})
 }
 return map
}
function cross(x,y){
 ctx.beginPath();ctx.moveTo(x-8,y);ctx.lineTo(x+8,y);ctx.moveTo(x,y-8);ctx.lineTo(x,y+8)
 ctx.strokeStyle='#101018';ctx.lineWidth=6;ctx.stroke();ctx.strokeStyle='#ffce54';ctx.lineWidth=3;ctx.stroke()
}
function draw(i,a,g){
 const ink='#121211',paper='#f7f7f3',red='#d72c15',muted='#494944',cyan='#59ffe1',gold='#ffce54';
 ctx.setTransform(screenEl.width/1280,0,0,screenEl.height/720,0,0);
 function rect(x,y,w,h,color){ctx.fillStyle=color;ctx.fillRect(x,y,w,h)}
 function type(str,x,y,size,bold=false,color=ink,align='left'){
  ctx.font=(bold?'700 ':'400 ')+size+'px "Helvetica Neue", Helvetica, Arial, sans-serif';
  ctx.letterSpacing=(bold?-.035*size:0)+'px';ctx.textAlign=align;ctx.fillStyle=color;ctx.fillText(str,x,y)
 }
 rect(0,0,1280,720,paper);rect(0,0,1280,4,ink);
 type('Ultrasound',22,46,32,true);
 type('Frame '+(g?.frame??i),617,44,21,true,ink,'right');
 type('Relative heatmap',663,46,32,true);
 type(a?(a.k?'Longitudinal / Tip':'Transverse / Center'):'Collecting context',1258,44,21,true,red,'right');
 ctx.drawImage(src,0,64,640,480);
 if(a)ctx.drawImage(heat,640,64,640,480);
 else{
  rect(640,64,640,480,'#10111a');
  type('Building the first window',686,284,31,true,paper);
  for(let j=0;j<10;j++)rect(686+j*55,313,49,8,j<=i?red:'#45454a');
  type((i+1)+' of 10 frames',686,362,21,false,paper);
 }
 for(let offset of a?[0,640]:[0]){
  if(a){
   ctx.beginPath();ctx.arc(offset+a.x*640,64+a.y*480,10,0,2*Math.PI);ctx.lineWidth=6;ctx.strokeStyle='#000a';ctx.stroke();ctx.lineWidth=3;ctx.strokeStyle=cyan;ctx.stroke()
  }
  if(g?.inside)cross(offset+g.x/src.width*640,64+g.y/src.height*480)
 }
 function metric(x,label,value,color=ink){
  type(label,x,575,19,false,muted);type(value,x,614,32,true,color)
 }
 metric(22,'X position',a?(a.x*src.width).toFixed(1)+' px':'—');
 metric(226,'Y position',a?(a.y*src.height).toFixed(1)+' px':'—');
 metric(430,'2D error',!g?'—':!g.inside?'Outside':a?a.err.toFixed(3)+' mm':'—',red);
 metric(663,'View score',a?a.view.toFixed(3):'—');
 metric(972,'Location score',a?a.mass.toFixed(3):'—');
 rect(22,638,1236,1,ink);
 rect(22,659,32,32,ink);ctx.beginPath();ctx.arc(38,675,9,0,Math.PI*2);ctx.strokeStyle=cyan;ctx.lineWidth=3;ctx.stroke();
 type('Prediction',65,682,20,true);
 if(g){rect(202,659,32,32,ink);cross(218,675);type('Ground truth / '+(g.target==='tip'?'Tip':'Center'),245,682,20,true)}
 type(!g?'No reference supplied':g.inside?'Reference frame '+g.frame:'Reference outside image · excluded',1258,682,19,false,muted,'right');
}
function link(id,blob,ext){let a=$(id);urls.push(a.href=URL.createObjectURL(blob));a.download=file.name.replace(/\.[^.]+$/,'')+'_prediction.'+ext;a.hidden=false}
async function run(){
 busy=true;cancel=false;clear();$('file').disabled=$('start').disabled=true;$('stop').hidden=false;say('Reading input…');
 let output,input,enc,format='mp4',fps=12,n=0,count=0,base,previous=-1,firstPrediction=0,buf=new Float32Array(10*N),readings=[],lines=['frame,time_s,source,view,target,x_px,y_px,view_score,location_score,source_frame,sim_time_s,gt_target,gt_x_px,gt_y_px,error_px,error_mm,within_1mm,correct_view,in_frame,success,pred_lateral_mm,pred_depth_mm,gt_lateral_mm,gt_depth_mm'];
 try{
 let zip=/\.zip$/i.test(file.name),entries,track,gt=null;
 if(zip){let size=0;let blobs=fflate.unzipSync(new Uint8Array(await file.arrayBuffer()),{filter:f=>{if(!/(?:\.png$|(?:^|\/)needle_position\.csv$)/i.test(f.name)||f.name.includes('__MACOSX'))return false;if((size+=f.originalSize)>500e6)throw Error('ZIP too large. Split the frames into separate experiments.');return true}});
 gt=truth(blobs);entries=Object.keys(blobs).filter(k=>/\.png$/i.test(k)).sort((a,b)=>a.localeCompare(b,'en',{numeric:true})).map(k=>[k,blobs[k]]);count=entries.length;if(count<10)throw Error('Include at least 10 PNG frames in the ZIP.');if(new Set(entries.map(([k])=>k.slice(0,k.lastIndexOf('/')+1))).size>1)throw Error('Use one folder of PNG frames per ZIP.')
 if(gt){let prev=-1;for(let [k] of entries){let g=gt.get(k.split('/').pop().slice(0,-4));if(!g||g.frame<=prev)throw Error('Ground truth does not match '+k);prev=g.frame}
 const vals=[...gt.values()];let rate=(vals.length-1)/(vals.at(-1).sim-vals[0].sim);if(rate>0&&rate<200)fps=rate}
 }else{input=new M.Input({formats:M.ALL_FORMATS,source:new M.BlobSource(file)});track=await input.getPrimaryVideoTrack();if(!track||!await track.canDecode())throw Error('Cannot decode this video. Try an H.264 MP4 or a ZIP of PNG frames.');let st=await track.computePacketStats();fps=st.averagePacketRate||12;count=st.packetCount||0}
 if(!gt)$('summary').textContent='Prediction only · No needle_position.csv found.'
 async function* frames(){if(zip){for(let [k,b] of entries){let im=await createImageBitmap(new Blob([b],{type:'image/png'}),{colorSpaceConversion:'none'});try{yield [im,n/fps,k]}finally{im.close()}}}else{for await(let f of new M.CanvasSink(track,{poolSize:2}).canvases())yield [f.canvas,f.timestamp,'video']}}
 let settings={width:screenEl.width,height:screenEl.height,bitrate:9000000},codec=await M.canEncodeVideo('avc',settings)?'avc':'vp9';
 if(codec==='vp9')format='webm';
 if(await M.canEncodeVideo(codec,settings)){output=new M.Output({format:format==='mp4'?new M.Mp4OutputFormat():new M.WebMOutputFormat(),target:new M.BufferTarget()});enc=new M.CanvasSource(screenEl,{codec,bitrate:settings.bitrate});output.addVideoTrack(enc);await output.start()}
 $('stage').hidden=false;
 for await(let [im,time,key] of frames()){
 if(cancel)break;let w=im.width,h=im.height;
 if(!n){src.width=w;src.height=h;base=time;if(Math.abs(fps-12)>.3||Math.abs(w/h-750/562)>.025)$('hint').textContent='The frame rate or aspect ratio differs from the training data. Predictions and scores may be unreliable.'}
 if(w!==src.width||h!==src.height)throw Error('All frames must have the same dimensions.');
 let g=gt?.get(key.split('/').pop().slice(0,-4))
 if(!n&&gt&&!align(gt,w,h)){gt=null;g=null;$('hint').textContent='Parent coordinates detected. Restore the original crop filename for reference comparison.'}
 if(g)g.inside=g.x>=0&&g.y>=0&&g.x<w&&g.y<h;
 dc.drawImage(im,0,0);buf.copyWithin(0,N);buf.set(resize(w,h),9*N);
 let a=n>=9?await predict(buf):null,t=Math.max(time-base,previous+0.0001);previous=t;if(n===9)firstPrediction=t;
 if(a&&g){a.inside=g.inside;a.px=Math.hypot(a.x*w-g.x,a.y*h-g.y);a.err=a.px*40/750;a.correct=!!a.k===(g.target==='tip')}
 if(a)lines.push([n,t.toFixed(6),key.replace(/[^a-zA-Z0-9_./]/g,'_').replace(/^-/, '_'),a.k?'longitudinal':'transverse',a.k?'tip':'centre',(a.x*w).toFixed(5),(a.y*h).toFixed(5),a.view.toFixed(7),a.mass.toFixed(7),...(g?[g.frame,Number.isFinite(g.sim)?g.sim:'',g.target,g.x,g.y,...(g.inside?[a.px.toFixed(5),a.err.toFixed(6),+(a.err<=1)]:['','','']),+a.correct,+g.inside,g.inside?+(a.correct&&a.err<=1):'']:Array(11).fill('')),(a.x-.5)*w/18.75,a.y*h/18.75,g?(g.x-w/2)/18.75:'',g?g.y/18.75:''].join(','));
 readings.push({t,a,n,w,h,g});draw(n,a,g);if(enc)await enc.add(t,1/fps);n++;$('bar').value=count?n/count:0;say('Processing frame '+n+(count?' / '+count:'')+'');if(n%3===0)await new Promise(r=>setTimeout(r,0))
 }
 if(cancel){say('Stopped');return}
 if(n<10)throw Error('At least 10 decodable frames are required.');
 report(readings.slice(9),gt);
 link('csv',new Blob([lines.join('\r\n')],{type:'text/csv'}),'csv');
 if(enc){await output.finalize();showMetrics=time=>{let lo=0,hi=readings.length;while(lo+1<hi){let mid=(hi+lo)>>1;if(readings[mid].t<=time+0.0001)lo=mid;else hi=mid}let {a,n,w,h,g}=readings[lo];$('metrics').textContent=a?[(a.k?"Longitudinal · Tip":"Transverse · Center"),"X "+(a.x*w).toFixed(1)+" px","Y "+(a.y*h).toFixed(1)+" px","View score "+a.view.toFixed(3),"Location score "+a.mass.toFixed(3),...(g?["GT "+g.target+" ("+g.x.toFixed(1)+", "+g.y.toFixed(1)+") px",g.inside?"Error "+a.err.toFixed(3)+" mm":"Outside image • excluded"]:[])].join("  |  "):"Collecting context"};showMetrics(firstPrediction);let blob=new Blob([output.target.buffer],{type:'video/'+format});link('save',blob,format);$('movie').onloadedmetadata=()=>{$('movie').currentTime=firstPrediction+0.001};$('movie').src=$('save').href;$('movie').hidden=false;screenEl.hidden=true;output=null}
 $('stats').textContent=n+' frames  /  '+(n-9)+' predictions';$('bar').value=1;say(enc?'Done. Play the video or download your results.':'Video encoding is unavailable. You can still download the CSV.')
 }catch(err){console.error(err);say('Processing failed · '+err.message)}
 finally{busy=false;$('file').disabled=$('start').disabled=false;$('stop').hidden=true;if(output)output.cancel().catch(()=>{});input?.dispose?.()}
}
$('start').onclick=run;init().catch(err=>{console.error(err);say('Open in an up-to-date Chrome or Edge browser. '+err.message)})



let showMetrics=null; $("movie").ontimeupdate=()=>showMetrics?.($("movie").currentTime);


function align(gt,w,h){
 const all=[...gt.values()],tip=all[0].target==='tip',id=file.name.match(/lhs(\d{3})_(\d)(?!\d)/i);
 const shift=id&&w===512&&h===384?offsets['lhs'+id[1]+'_'+(+tip)+'_'+id[2]]:null;
 const parent=all.every(g=>Math.hypot(g.x-(g.l+20)*18.75,g.y-g.d*18.75)<.1);
 if(parent&&(w!==750||h!==562)){
   if(!shift)return false;
   for(const g of all){g.x-=shift[0];g.y-=shift[1]}
   $('hint').textContent='Reference corrected using the saved crop offset ('+shift.join(', ')+') px. Keep the original ZIP filename.';
 }
 return true
}
const pct=(k,n)=>n?(100*k/n).toFixed(1)+'%':'—'
function report(data,gt){
 const valid=data.filter(r=>r.a.inside),n=valid.length,total=data.length;
 const avg=fn=>valid.reduce((s,r)=>s+fn(r),0)/n;
 const hits=valid.filter(r=>r.a.correct&&r.a.err<=1).length;
 const cards=gt?[['Valid targets',n+' / '+total],['Mean error',n?avg(r=>r.a.err).toFixed(3)+' mm':'—'],['Correct view',pct(valid.filter(r=>r.a.correct).length,n)],['Success ≤ 1 mm',pct(hits,n)]]:
 [['Predictions',total],['Transverse',data.filter(r=>!r.a.k).length],['Longitudinal',data.filter(r=>r.a.k).length],['Mean view score',pct(data.reduce((s,r)=>s+r.a.view,0),total)]];
 $('summary').innerHTML=cards.map(([k,v])=>'<div><small>'+k+'</small><strong>'+v+'</strong></div>').join('');
 $('results').hidden=false;
 $('note').textContent=gt?(total-n)+' out-of-frame targets excluded. Success requires the correct view and a 2D error of at most 1 mm.':'No usable reference. Showing model scores only.';
 const plot=(title,X,Y,kind)=>{
 const points=kind===0?data:valid, scatter=kind===2;
 const xs=points.map(X),ys=points.map(Y);
 let x0=Math.min(...xs),x1=Math.max(...xs),y0=0,y1=kind===1?Math.max(1.15,...ys):1;
 if(scatter){x0=y0=Math.min(...xs,...ys)-.1;x1=y1=Math.max(...xs,...ys)+.1}
 if(x1===x0)x1++;
 const x=v=>60+370*(v-x0)/(x1-x0),y=v=>201-169*(v-y0)/(y1-y0);
 let s='<svg viewBox="0 0 460 258" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="'+title+'"><text x="10" y="18" fill="#111" font-weight="700" font-size="15">'+title+'</text>';
 const line=(a,b,c,d,col)=>'<path d="M'+a+' '+b+' L'+c+' '+d+'" stroke="'+col+'" stroke-dasharray="5 4"/>';
 for(let i=0;i<=4;i++){
 let a=x0+(x1-x0)*i/4,b=y0+(y1-y0)*i/4;
 s+=line(60,y(b),430,y(b),'#cdcdc7')+'<text text-anchor="end" x="52" y="'+(y(b)+4)+'">'+b.toFixed(2)+'</text><text text-anchor="middle" x="'+x(a)+'" y="222">'+a.toFixed(scatter?2:0)+'</text>'
 }
 if(scatter)s+=line(60,201,430,32,'#777');
 else if(kind===1)s+=line(60,y(1),430,y(1),'#d82d13');
 else s+='<polyline fill="none" stroke="#777" points="'+xs.map((v,i)=>x(v)+','+y(ys[i])).join(' ')+'"/>';
 points.forEach((r,i)=>{s+='<circle cx="'+x(xs[i])+'" cy="'+y(ys[i])+'" r="3.5" fill="'+(r.g&&!r.a.correct?'#e33118':'#111')+'"><title>Frame '+(r.g?.frame??r.n)+' · '+ys[i].toFixed(3)+'</title></circle>'});
 s+='<text x="245" y="248" text-anchor="middle">'+(scatter?'Ground truth (mm) · dashed line = perfect agreement':'Frame')+'</text></svg>';
 $('charts').insertAdjacentHTML('beforeend',s);
 };
 const frame=r=>r.g?.frame??r.n;
 if(n){
 plot('Lateral prediction from center (mm)',r=>(r.g.x-r.w/2)/18.75,r=>(r.a.x-.5)*r.w/18.75,2);
 plot('Depth prediction from top (mm)',r=>r.g.y/18.75,r=>r.a.y*r.h/18.75,2);
 plot('Position error (mm) · 1 mm threshold',frame,r=>r.a.err,1)
 }else plot('View score',frame,r=>r.a.view,0);
 plot('Location score · within 1 mm',frame,r=>r.a.mass,0);
}
const offsets=__OFFSETS__;
