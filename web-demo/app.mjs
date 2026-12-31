import {CLASSES,SIZE,reward,preprocess,decode} from './detector.mjs';
const $=id=>document.getElementById(id);
const video=$('video'), canvas=$('canvas'), ctx=canvas.getContext('2d');
const raw=document.createElement('canvas'), rawCtx=raw.getContext('2d');
const storageKey='plasticsense-browser-demo-v1';
let stream=null, hasImage=false, busy=false, session=null, loading=null, detection=null, credited=false, history=[];
try {const saved=JSON.parse(localStorage.getItem(storageKey)||'[]');if(Array.isArray(saved)) history=saved.filter(r=>r&&CLASSES[r.classId]&&Number.isFinite(r.grams)&&Number.isFinite(r.points)&&typeof r.time==='string').slice(0,200);}catch{}
const money=n=>new Intl.NumberFormat('en-IN',{style:'currency',currency:'INR'}).format(n);
function msg(text,error=false){$('message').textContent=text;$('message').classList.toggle('error',error);}
function badge(text,state=''){$('modelStatus').className='pill '+state;$('modelStatus').replaceChildren(Object.assign(document.createElement('span'),{className:'dot'}),document.createTextNode(' '+text));}
function stopStream(){if(stream){stream.getTracks().forEach(t=>t.stop());stream=null;}video.srcObject=null;video.hidden=true;}
function controls(){
  $('scan').disabled=busy||(!stream&&!hasImage);
  $('scan').textContent=stream?'Capture & analyze':'Analyze image';
  $('cameraBtn').disabled=busy;
  $('cameraBtn').textContent=stream?'■ Stop camera':'◉ Start camera';
  $('upload').disabled=busy;$('uploadLabel').classList.toggle('disabled',busy);
  $('threshold').disabled=busy;
  updateReward();
}
function clearResult(){
  detection=null;
  $('result').hidden=true;$('noResult').hidden=true;$('resultEmpty').hidden=false;
  $('decisionTag').textContent='Awaiting scan';$('latency').textContent='—';
  updateReward();
}
function updateReward(){
  const grams=Number($('weight').value);
  const r=detection?reward(detection.classId,grams):null;
  $('points').textContent=r?r.points.toFixed(2):'—';$('rupees').textContent=r?money(r.rupees):'—';
  if(detection){
    const c=CLASSES[detection.classId];
    $('formula').textContent=r?`${c.base} base points + ${(grams/1000).toFixed(3)} kg × ${c.rate} pts/kg. 10 points = ₹1.`:'Enter a positive weight up to 5,000 g.';
  }else $('formula').textContent='Identify one supported item to calculate its incentive.';
  $('credit').disabled=busy||!r||credited;
  $('credit').textContent=credited?'Deposit simulated ✓':'Simulate deposit';
}
function displayRaw(){
  if(!hasImage)return;
  canvas.width=raw.width;canvas.height=raw.height;ctx.drawImage(raw,0,0);canvas.hidden=false;
  $('placeholder').hidden=true;video.hidden=true;
}
function setFrame(source,w,h,label){
  // Limit display bitmap memory but retain enough resolution for 640px inference.
  const ratio=Math.min(1,1920/Math.max(w,h));raw.width=Math.max(1,Math.round(w*ratio));raw.height=Math.max(1,Math.round(h*ratio));rawCtx.drawImage(source,0,0,raw.width,raw.height);
  hasImage=true;credited=false;clearResult();displayRaw();
  $('sourceTag').hidden=false;$('sourceTag').textContent=label;
}
async function getSession(){
  if(session)return session;
  if(loading)return loading;
  loading=(async()=>{
    badge('Loading model…','loading');
    if(!globalThis.ort)throw Error('ONNX Runtime could not load. Check internet access to jsDelivr and reload.');
    ort.env.wasm.numThreads=1;
    ort.env.wasm.wasmPaths='https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/';
    const modelURL=new URL('./models/plasticsense.onnx',location.href);
    const response=await fetch(modelURL);
    if(!response.ok)throw Error('Model file not found. Place plasticsense.onnx in web-demo/models/.');
    const data=await response.arrayBuffer();
    const candidate=await ort.InferenceSession.create(data,{executionProviders:['wasm'],graphOptimizationLevel:'all'});
    if(candidate.inputNames.length!==1||candidate.outputNames.length!==1) {await candidate.release();throw Error('Expected a single-input, single-output YOLO model.');}
    session=candidate;badge('Model ready','ready');return session;
  })();
  try{return await loading;}catch(e){badge('Model unavailable','error');throw e;}finally{loading=null;}
}
function draw(boxes){
  displayRaw();
  const unit=Math.max(1,canvas.width/640), font=Math.max(12,14*unit);
  ctx.lineWidth=2.5*unit;ctx.font=`600 ${font}px system-ui`;ctx.textBaseline='top';
  boxes.forEach((b,i)=>{
    const c=CLASSES[b.classId],color=c.route==='Mechanical'?'#a9f6a2':'#ffce73';
    ctx.strokeStyle=color;ctx.strokeRect(b.x1,b.y1,b.x2-b.x1,b.y2-b.y1);
    const label=`${c.code} ${(100*b.score).toFixed(1)}%`, tw=ctx.measureText(label).width+12*unit;
    const left=Math.max(0,Math.min(b.x1,canvas.width-tw)),top=Math.max(0,b.y1-font-8*unit);
    ctx.fillStyle=color;ctx.fillRect(left,top,tw,font+8*unit);ctx.fillStyle='#111b13';ctx.fillText(label,left+6*unit,top+4*unit);
  });
}
function showResult(boxes){
  $('resultEmpty').hidden=true;
  if(!boxes.length){$('noResult').hidden=false;$('decisionTag').textContent='Unconfirmed';updateReward();return;}
  const top=boxes[0],c=CLASSES[top.classId];
  $('result').hidden=false;$('polymer').textContent=c.code;$('confidence').textContent=(top.score*100).toFixed(1)+'%';
  $('polymerName').textContent=c.name;$('routeName').textContent=c.route+' recycling';$('bin').textContent='Bin '+c.bin;
  $('route').classList.toggle('chemical',c.route==='Chemical');
  $('decisionTag').textContent=boxes.length===1?'Candidate identified':'Multiple candidates';
  $('detectionNote').textContent=boxes.length===1?'Visual model prediction — not a chemical material test.':`${boxes.length} candidate boxes. Isolate one item and scan again to simulate a deposit.`;
  detection=boxes.length===1?top:null;updateReward();
}
async function analyze(){
  if(busy||(!stream&&!hasImage))return;
  busy=true;controls();clearResult();
  try{
    if(stream){
      if(!video.videoWidth)throw Error('Camera is not ready. Wait a moment and try again.');
      setFrame(video,video.videoWidth,video.videoHeight,'Camera snapshot');stopStream();
    }
    displayRaw();msg('Preparing the model and processing your image…');
    const model=await getSession();const {data,g}=preprocess(raw,raw.width,raw.height);
    const input=new ort.Tensor('float32',data,[1,3,SIZE,SIZE]);
    let outputs;
    const t=performance.now();
    try{
      outputs=await model.run({[model.inputNames[0]]:input});
      const output=outputs[model.outputNames[0]],boxes=decode(output.data,output.dims,g,Number($('threshold').value)/100,.45);
      $('latency').textContent=Math.round(performance.now()-t)+' ms';
      draw(boxes);showResult(boxes);
      msg(boxes.length===1?'Scan complete. Enter the estimated weight to simulate a deposit.':boxes.length?'Scan complete. Isolate a single item before depositing.':'No confident polymer detection. Try a clearer photo or a different item.');
    }finally{input.dispose?.();if(outputs)Object.values(outputs).forEach(t=>t.dispose?.());}
  }catch(e){console.error(e);clearResult();msg(e.message||String(e),true);}
  finally{busy=false;controls();}
}
$('upload').addEventListener('change',async e=>{
  const file=e.target.files[0];e.target.value='';if(!file||busy)return;
  busy=true;controls();const url=URL.createObjectURL(file);
  try{
    const image=new Image();image.src=url;await image.decode();stopStream();
    setFrame(image,image.naturalWidth,image.naturalHeight,'Uploaded image');msg('Image ready. Select Analyze image to run YOLO11s.');
  }catch(err){msg('Could not read this image. Try JPG, PNG or WebP.',true);}
  finally{URL.revokeObjectURL(url);busy=false;controls();}
});
$('cameraBtn').addEventListener('click',async()=>{
  if(busy)return;
  if(stream){stopStream();if(hasImage)displayRaw();else{$('placeholder').hidden=false;$('sourceTag').hidden=true;}msg('Camera stopped.');controls();return;}
  busy=true;controls();
  try{
    if(!navigator.mediaDevices?.getUserMedia)throw Error('Camera access requires HTTPS or localhost and a supported browser.');
    stream=await navigator.mediaDevices.getUserMedia({video:{facingMode:{ideal:'environment'},width:{ideal:1280},height:{ideal:720}},audio:false});
    video.srcObject=stream;await video.play();
    hasImage=false;credited=false;clearResult();
    canvas.hidden=true;$('placeholder').hidden=true;video.hidden=false;$('sourceTag').hidden=false;$('sourceTag').textContent='Live camera';
    msg('Camera active. Position one item and select Capture & analyze.');
  }catch(e){stopStream();if(hasImage)displayRaw();else{$('placeholder').hidden=false;$('sourceTag').hidden=true;}msg('Camera unavailable: '+(e.message||String(e)),true);}
  finally{busy=false;controls();}
});
$('scan').addEventListener('click',analyze);
$('threshold').addEventListener('input',()=>{$('thresholdVal').textContent=$('threshold').value+'%';if(hasImage){clearResult();displayRaw();msg('Threshold changed. Analyze the image again.');}});
$('weight').addEventListener('input',updateReward);
function renderHistory(){
  const total=history.reduce((sum,r)=>sum+r.points,0);
  $('total').textContent=total.toFixed(2);$('totalRs').textContent=money(total/10);$('count').textContent=history.length;
  const body=$('history');body.replaceChildren();
  if(!history.length){const tr=body.insertRow();const td=tr.insertCell();td.colSpan=5;td.textContent='No demo deposits yet.';return;}
  history.forEach(r=>{const tr=body.insertRow(),c=CLASSES[r.classId];[c.code,c.route+' · Bin '+c.bin,r.grams.toFixed(1)+' g',r.points.toFixed(2),new Date(r.time).toLocaleString()].forEach(v=>tr.insertCell().textContent=v);});
}
function persist(){try{localStorage.setItem(storageKey,JSON.stringify(history));}catch{msg('Browser storage is unavailable. History is kept for this page session only.',true);}}
$('credit').addEventListener('click',()=>{
  if(credited||busy||!detection)return;
  const grams=Number($('weight').value),r=reward(detection.classId,grams);if(!r)return;
  if(history.length>=200){msg('Demo history is full. Clear it before continuing.',true);return;}
  history.unshift({classId:detection.classId,grams,points:r.points,time:new Date().toISOString()});credited=true;renderHistory();updateReward();msg('Simulated deposit credited. No hardware was actuated and no money was transferred.');persist();
});
$('reset').addEventListener('click',()=>{if(history.length&&confirm('Clear the simulated deposit history in this browser?')){history=[];renderHistory();persist();}});
window.addEventListener('pagehide',stopStream);
renderHistory();controls();
