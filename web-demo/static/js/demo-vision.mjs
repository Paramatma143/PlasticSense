import {CLASSES, SIZE, preprocess, decode} from '../../detector.mjs';
const $=id=>document.getElementById(id),video=$('demo-video'),canvas=$('live-stream-img'),ctx=canvas.getContext('2d'),cameraSelect=$('sample-select');
const source=document.createElement('canvas'),sourceCtx=source.getContext('2d');
let stream=null, generation=0, model=null, modelState='idle', loading=null, last=null, queue=Promise.resolve(), active=false, sourceMode='', lastError='',timer=null;
const emit = (state, text, extra={})=>{
  lastError=state==='CAMERA_UNAVAILABLE'||state==='MODEL_UNAVAILABLE'?text:'';
  $('demo-camera-message').textContent=text;
  $('demo-camera-message').style.color=lastError?'#F87171':'';
  window.dispatchEvent(new CustomEvent('plasticsense-vision',{detail:{camera_state:state,is_valid:false,primary_material:null,primary_confidence:0,...extra}}));
};
function blank(){canvas.hidden=true;video.hidden=true;$('demo-preview-empty').hidden=false;}
function stop(invalidate=true){
  if(invalidate) generation++;
  clearTimeout(timer);timer=null;active=false;last=null;
  if(stream)stream.getTracks().forEach(t=>t.stop());stream=null;video.srcObject=null;sourceMode='';
  blank();$('demo-feed-label').textContent='OPTICAL FEED';
}
function close(){stop();emit('CAMERA_IDLE','Start the camera or upload an image.');}
async function runtime(){
 if(globalThis.ort)return globalThis.ort;
 await new Promise((resolve,reject)=>{
  const script=document.createElement('script');script.src='https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/ort.min.js';
  script.onload=resolve;script.onerror=()=>{script.remove();reject(Error('ONNX Runtime could not download. Check your internet connection and retry.'));};document.head.appendChild(script);
 });
 if(!globalThis.ort)throw Error('ONNX Runtime was not loaded.');return globalThis.ort;
}
async function ensureModel(){
 if(model)return model;if(loading)return loading;
 modelState='loading';
 loading=(async()=>{
  const ort=await runtime();
  ort.env.wasm.numThreads=1;
  ort.env.wasm.wasmPaths='https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/';
  const res=await fetch(new URL('../../models/plasticsense.onnx',import.meta.url));
  if(!res.ok)throw Error('Model missing. Keep your ONNX file at web-demo/models/plasticsense.onnx.');
  const candidate=await ort.InferenceSession.create(await res.arrayBuffer(),{executionProviders:['wasm'],graphOptimizationLevel:'all'});
  if(candidate.inputNames.length!==1||candidate.outputNames.length!==1){await candidate.release();throw Error('Unexpected YOLO model input/output count.');}
  model=candidate;modelState='ready';return model;
 })();
 try{return await loading;}catch(e){modelState='error';throw e;}finally{loading=null;}
}
function copyFrame(input,w,h){
 const ratio=Math.min(1,1280/Math.max(w,h));
 source.width=Math.max(1,Math.round(w*ratio));source.height=Math.max(1,Math.round(h*ratio));
 sourceCtx.drawImage(input,0,0,source.width,source.height);
}
function show(boxes){
 canvas.width=source.width;canvas.height=source.height;ctx.drawImage(source,0,0);
 const scale=Math.max(1,canvas.width/640),font=14*scale;ctx.font='600 '+font+'px system-ui';ctx.lineWidth=2.2*scale;ctx.textBaseline='top';
 for(const b of boxes){
  const c=CLASSES[b.classId],color=c.route==='Mechanical'?'#10B981':'#C084FC',x=b.x1,y=b.y1;
  ctx.strokeStyle=color;ctx.strokeRect(x,y,b.x2-x,b.y2-y);
  const label=c.code+' '+(b.score*100).toFixed(1)+'%',w=ctx.measureText(label).width+10*scale,top=Math.max(0,y-font-6*scale),left=Math.max(0,Math.min(x,canvas.width-w));
  ctx.fillStyle=color;ctx.fillRect(left,top,w,font+6*scale);ctx.fillStyle='#071319';ctx.fillText(label,left+5*scale,top+3*scale);
 }
 canvas.hidden=false;video.hidden=sourceMode!=='camera';$('demo-preview-empty').hidden=true;
}
function infer(g){
 // Serialize runs even if a source change occurs while a previous inference is outstanding.
 const work=queue.catch(()=>{}).then(async()=>{
  if(g!==generation||!active)return;
  try{
   if(!model){emit('MODEL_LOADING','Loading YOLO11s model (37 MB); first scan may take a while.');await ensureModel();}
   if(g!==generation||!active)return;
   if(sourceMode==='camera'){
    if(!stream||!video.videoWidth||video.readyState<2){timer=setTimeout(()=>infer(g),150);return;}
    copyFrame(video,video.videoWidth,video.videoHeight);
   }
   const {data,g:geometry}=preprocess(source,source.width,source.height), tensor=new ort.Tensor('float32',data,[1,3,SIZE,SIZE]);
   let out,boxes;const start=performance.now();
   try{out=await model.run({[model.inputNames[0]]:tensor});const result=out[model.outputNames[0]];boxes=decode(result.data,result.dims,geometry,.35,.45);}
   finally{tensor.dispose?.();if(out)Object.values(out).forEach(t=>t.dispose?.());}
   if(g!==generation||!active)return;
   const ms=Math.round(performance.now()-start);show(boxes);
   $('demo-feed-label').textContent=(sourceMode==='camera'?'LIVE':'IMAGE')+' · '+ms+' ms';
   if(boxes.length===1){
    const b=boxes[0];
    last={classId:b.classId,score:b.score,at:Date.now(),token:crypto.randomUUID?.()||String(Date.now())+'-'+Math.random(),snapshot:canvas.toDataURL('image/jpeg',.8).split(',')[1],mode:sourceMode};
    emit('DETECTING','One candidate detected. Verify the item and enter its demo weight.',{is_valid:true,primary_material:CLASSES[b.classId].code,primary_confidence:b.score});
   }else{
    last=null;emit(boxes.length?'MULTIPLE':'NO_DETECTION',boxes.length?'Multiple candidates: isolate one plastic item.':'No confident polymer candidate. Adjust the item or lighting.');
   }
   if(sourceMode==='camera') timer=setTimeout(()=>infer(g),100);
  }catch(e){
   if(g!==generation||!active)return;
   console.error(e);last=null;active=false;
   emit('MODEL_UNAVAILABLE',e.message||String(e)); 
  }
 });
 queue=work;return work;
}
async function enumerate(){
 try{
  const devices=(await navigator.mediaDevices.enumerateDevices()).filter(d=>d.kind==='videoinput'&&d.deviceId);
  const current=stream?.getVideoTracks()[0]?.getSettings()?.deviceId||cameraSelect.value;
  cameraSelect.replaceChildren(new Option('Default camera','default'));
  devices.forEach((d,i)=>cameraSelect.add(new Option(d.label||('Camera '+(i+1)),d.deviceId)));
  if([...cameraSelect.options].some(o=>o.value===current))cameraSelect.value=current;
 }catch{}
}
async function startCamera(){
 stop();const g=generation;active=true;sourceMode='camera';
 emit('CAMERA_IDLE','Requesting browser webcam permission…');
 try{
  if(!navigator.mediaDevices?.getUserMedia)throw Error('Camera needs localhost or HTTPS in a supported browser.');
  const choice=cameraSelect.value;
  const candidate=await navigator.mediaDevices.getUserMedia({audio:false,video:choice==='default'?{width:{ideal:640},height:{ideal:480},facingMode:{ideal:'environment'}}:{deviceId:{exact:choice},width:{ideal:640},height:{ideal:480}}});
  if(g!==generation||!active){candidate.getTracks().forEach(t=>t.stop());return;}
  stream=candidate;video.srcObject=stream;video.hidden=false;$('demo-preview-empty').hidden=true;await video.play();
  if(g!==generation||!active)return;
  candidate.getVideoTracks().forEach(t=>t.addEventListener('ended',()=>{if(g===generation){stop();emit('CAMERA_UNAVAILABLE','Camera disconnected. Reconnect and click Start camera / retry.');}}));
  enumerate();emit('MODEL_LOADING','Camera active. Preparing model…');infer(g);
 }catch(e){
  if(g!==generation)return;
  stop();emit('CAMERA_UNAVAILABLE',(e.name?e.name+': ':'')+(e.message||String(e))+' — allow permission, select another camera, or upload an image.');
 }
}
async function upload(file){
 if(!file)return;
 stop();const g=generation;active=true;sourceMode='image';
 const url=URL.createObjectURL(file);
 try{
  const img=new Image();img.src=url;await img.decode();if(g!==generation||!active)return;
  copyFrame(img,img.naturalWidth,img.naturalHeight);show([]);$('demo-feed-label').textContent='UPLOADED IMAGE';
  emit('MODEL_LOADING','Analyzing uploaded image…');infer(g);
 }catch(e){if(g===generation){stop();emit('CAMERA_IDLE','Could not read that image. Try JPEG or PNG.');}}
 finally{URL.revokeObjectURL(url);}
}
function take(){
 if(!last||!active||last.mode==='camera'&&Date.now()-last.at>10000)return null;
 const snapshot=last;last=null;stop();return snapshot;
}
window.demoVision={startCamera,close,take,status:()=>({camera:!!stream,model:modelState}),current:()=>last};
$('demo-camera-start').addEventListener('click',startCamera);
$('demo-camera-stop').addEventListener('click',close);
cameraSelect.addEventListener('change',startCamera);
$('demo-upload').addEventListener('change',e=>{upload(e.target.files[0]);e.target.value='';});
document.querySelector('label[for="demo-upload"]').addEventListener('keydown',e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();$('demo-upload').click();}});
window.addEventListener('pagehide',close);
