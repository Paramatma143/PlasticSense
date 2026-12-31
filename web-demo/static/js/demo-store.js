/* Browser-only simulation ledger. No backend calls, private accounts or real money. */
(function(root){
'use strict';
const KEY='plasticsense-original-browser-demo-v2';
const classes=[
 {code:'PET',name:'Polyethylene Terephthalate',route:'Mechanical',bin:2,base:5,rate:250,color:'#148CEB'},
 {code:'HDPE',name:'High-Density Polyethylene',route:'Mechanical',bin:2,base:6,rate:280,color:'#32CD32'},
 {code:'PVC',name:'Polyvinyl Chloride',route:'Chemical',bin:1,base:2,rate:80,color:'#C832C8'},
 {code:'LDPE',name:'Low-Density Polyethylene',route:'Chemical',bin:1,base:3,rate:150,color:'#FFD700'},
 {code:'PP',name:'Polypropylene',route:'Mechanical',bin:2,base:4.5,rate:220,color:'#FF8C00'},
 {code:'PS',name:'Polystyrene',route:'Chemical',bin:1,base:2.5,rate:100,color:'#F05050'}];
const blank=()=>({records:[],redemptions:[],session:null});
let fallback=blank(), useMemory=false;
const now=()=>Math.floor(Date.now()/1000);
const round=n=>Math.round((n+Number.EPSILON)*100)/100;
const money=n=>'₹ '+Number(n).toFixed(2);
const id=()=>root.crypto?.randomUUID?.()||Date.now().toString(36)+'-'+Math.random().toString(36).slice(2,11);
const validWeight=g=>Number.isFinite(g)&&g>=1&&g<=5000;
function rate(classId,grams){const c=classes[classId];if(!c||!validWeight(grams))throw Error('Enter a simulated weight of 1–5000 g.');return {points:round(c.base+grams/1000*c.rate),amount:round((c.base+grams/1000*c.rate)/10)};}
function read(){
 if(useMemory)return fallback;
 try{const s=JSON.parse(root.localStorage.getItem(KEY)||'null');if(!s||!Array.isArray(s.records)||!Array.isArray(s.redemptions))return blank();
 s.records=s.records.filter(r=>classes[r.classId]&&validWeight(r.grams)&&Number.isFinite(r.score)&&r.score>=0&&r.score<=1&&Number.isFinite(r.created_at)&&Math.abs(r.created_at)<8.64e12&&typeof r.id==='string').slice(0,500);
 s.redemptions=s.redemptions.filter(r=>typeof r.redemption_id==='string'&&Number.isFinite(r.created_at)&&r.points_spent===100).slice(0,500);
 if(s.session&&(!/^[A-Z0-9]{8}$/.test(s.session.code)||!Number.isFinite(s.session.expires_at)||!['active','claimed','completed'].includes(s.session.status)))s.session=null;
 return s;
 }catch{useMemory=true;return fallback;}
}
function write(s){
 fallback=s;
 if(!useMemory){try{root.localStorage.setItem(KEY,JSON.stringify(s));}catch{useMemory=true;}}
 if(root.dispatchEvent&&typeof Event!=='undefined')root.dispatchEvent(new Event('plasticsense-demo-change'));
}
function status(s){const session=s.session;if(!session)return null;return {...session,status:session.status!=='completed'&&session.expires_at<=now()?'expired':session.status};}
function balance(s){return round(s.records.filter(r=>r.credited).reduce((sum,r)=>sum+rate(r.classId,r.grams).points,0)-s.redemptions.length*100);}
function summary(s=read()){
 const pts=Math.max(0,balance(s)),session=status(s);
 return {customer:{name:'Demo Customer',phone:'Browser-local demo wallet',is_demo:true},points:pts,points_to_redemption:Math.max(0,round(100-pts)),can_redeem:pts>=100,active_claim:session?.status==='claimed'?session:null,
 deposits:s.records.filter(r=>r.credited).map(r=>({polymer_code:classes[r.classId].code,weight_grams:r.grams,created_at:r.created_at,reward_amount:rate(r.classId,r.grams).amount,points_awarded:rate(r.classId,r.grams).points,is_demo:true})),
 redemptions:s.redemptions.map(r=>({...r,value_rupees:10,points_spent:100}))};
}
function newSession(force=false){
 const s=read(),old=status(s);
 if(old?.status==='claimed'||(!force&&old?.status==='active'))return old;
 let code; do{code=Math.random().toString(36).slice(2,10).toUpperCase().padEnd(8,'X');}while(code===old?.code);
 s.session={code,status:'active',machine_id:'PS-DEMO',expires_at:now()+300};write(s);return s.session;
}
function findSession(s,code){
 const t=status(s);
 if(!t||t.code!==code)throw Error('Session is not in this browser. Open the QR link in the same browser as the demo machine dashboard. Cross-device linking needs a backend.');
 if(!['active','claimed'].includes(t.status))throw Error('This session has expired or has already been used. Generate a new QR code.');
 return t;
}
function claim(code){const s=read(),t=findSession(s,code);s.session={...t,status:'claimed'};write(s);return s.session;}
function record(detection,grams,seed=false){
 const {classId,score}=detection,c=classes[classId];
 if(!c||!Number.isFinite(score)||score<.35||score>1)throw Error('No valid single-item detection.');
 const r=rate(classId,grams),s=read(),token=detection.token||id();
 if(s.records.some(x=>x.id===token))throw Error('This detection was already processed.');
 if(s.records.length>=500)throw Error('Demo ledger is full. Clear demo data before continuing.');
 const linked=!seed&&status(s)?.status==='claimed';
 const row={id:token,classId,grams,score,created_at:now(),credited:linked,seed:!!seed};
 s.records.unshift(row);if(linked)s.session={...s.session,status:'completed'};write(s);
 return {success:true,polymer_code:c.code,polymer_name:c.name,confidence_formatted:(score*100).toFixed(1)+'%',weight_formatted:grams.toFixed(1)+' g',is_mock_weight:true,category:c.route,bin_id:'Bin '+c.bin,reward_formatted:money(r.amount),customer_points:r.points,credited:linked,transaction_id:row.id,snapshot_base64:detection.snapshot||null};
}
function dashboard(){
 const s=read(), all=s.records, today=new Date().toDateString(),isToday=r=>new Date(r.created_at*1000).toDateString()===today, rows=all.filter(isToday);
 const kg=(list,route)=>list.filter(r=>!route||classes[r.classId].route===route).reduce((n,r)=>n+r.grams,0)/1000;
 const total=kg(rows),mech=kg(rows,'Mechanical'),chem=kg(rows,'Chemical'),amount=round(rows.reduce((n,r)=>n+rate(r.classId,r.grams).amount,0));
 const days=Array.from({length:7},(_,i)=>{const d=new Date();d.setDate(d.getDate()-(6-i));return d;});
 const trend=days.map(d=>all.filter(r=>new Date(r.created_at*1000).toDateString()===d.toDateString()));
 const v=root.demoVision?.status?.()||{camera:false,model:'idle'};
 return {
 summary:{total_weight_kg:total,total_items:rows.length,total_reward:amount,total_reward_formatted:money(amount),mechanical_weight_kg:mech,chemical_weight_kg:chem,mechanical_percentage:total?Math.round(mech/total*100):0,chemical_percentage:total?Math.round(chem/total*100):0},
 status:{camera:{connected:v.camera,status:v.camera?'Connected':'Not active',details:v.camera?'Browser webcam stream':'Open intake to select camera'},yolo11s:{ready:v.model==='ready',status:v.model==='ready'?'Ready':v.model==='loading'?'Loading':v.model==='error'?'Unavailable':'Not loaded',details:'YOLO11s ONNX · browser CPU/WASM'},load_cell:{connected:false,status:'Simulated',details:'Manual demo weight',mode:'No physical HX711'},esp32:{connected:false,status:'Simulated',details:'Virtual bin routing; no physical actuation'}},
 charts:{polymer_distribution:{labels:classes.map(c=>c.code),counts:classes.map((_,i)=>all.filter(r=>r.classId===i).length),weights_kg:classes.map((_,i)=>kg(all.filter(r=>r.classId===i))),colors:classes.map(c=>c.color),total_items:all.length},category_distribution:{labels:['Mechanical','Chemical'],weights_kg:[kg(all,'Mechanical'),kg(all,'Chemical')],mechanical_kg:kg(all,'Mechanical'),chemical_kg:kg(all,'Chemical'),colors:['#10B981','#8B5CF6']},seven_day_trend:{labels:days.map(d=>d.toLocaleDateString(undefined,{weekday:'short',day:'numeric'})),total_weights_kg:trend.map(l=>kg(l)),mechanical_weights_kg:trend.map(l=>kg(l,'Mechanical')),chemical_weights_kg:trend.map(l=>kg(l,'Chemical'))}},
 history:all.slice(0,100).map(r=>{const c=classes[r.classId],d=new Date(r.created_at*1000);return {time_str:d.toLocaleTimeString(),datetime_str:d.toISOString(),polymer_code:c.code,polymer_name:c.name,polymer_color:c.color,confidence_pct:r.seed?'Sample':(r.score*100).toFixed(1)+'%',weight_grams:r.grams,weight_display:r.grams.toFixed(1)+' g (demo)',category:c.route,category_badge_class:c.route==='Mechanical'?'badge-mechanical':'badge-chemical',reward_formatted:money(rate(r.classId,r.grams).amount)}})};
}
function seed(){const s=read();if(s.records.some(r=>r.seed))return;for(let i=0;i<classes.length;i++){if(s.records.length>=500)break;s.records.unshift({id:id(),classId:i,grams:85+(i*73),score:.85,created_at:now()-i*300,credited:false,seed:true});}write(s);}
function clear(){write(blank());}
function redeem(key){
 const s=read(),existing=s.redemptions.find(r=>r.key===key);
 if(existing)return existing;
 if(balance(s)<100)throw Error('At least 100 demo points are required.');
 if(s.redemptions.length>=500)throw Error('Demo voucher history is full.');
 const r={key,redemption_id:'DEMO-'+id().slice(0,8).toUpperCase(),created_at:now(),value_rupees:10,points_spent:100};s.redemptions.unshift(r);write(s);return r;
}
function response(data,status=200){return {ok:status===200,status,json:async()=>data};}
async function demoFetch(path,options={}){
 try {
  const u=new URL(path,root.location?.href||'http://localhost/'),p=u.pathname;
  if(p==='/api/dashboard')return response(dashboard());
  if(p==='/api/storage/seed-demo'){seed();return response({success:true});}
  if(p==='/api/storage/clear'){clear();return response({success:true});}
  if(p==='/api/sample-images')return response({images:[]});
  if(p==='/api/machine/session'){
    const t=newSession(u.searchParams.get('new')==='true');
    return response({...t,claim_url:new URL('./scan.html?code='+t.code,root.location.href).href,customer_name:t.status==='claimed'?'Demo Customer':null});
  }
  if(p==='/portal/api/me')return response(summary());
  if(p==='/portal/api/redeem'){const b=JSON.parse(options.body||'{}');return response({redemption:redeem(b.idempotency_key||id())});}
  const m=p.match(/^\/portal\/api\/machine-session\/([A-Z0-9]+)(\/claim)?$/);
  if(m){const t=m[2]?claim(m[1]):findSession(read(),m[1]);return response({session:{...t,claimed_by_me:t.status==='claimed',expires_in_s:Math.max(0,t.expires_at-now())}});}
  return response({detail:'Unavailable in the browser demo.'},404);
 }catch(e){return response({detail:e.message||String(e)},400);}
}
root.DemoStore={classes,rate,summary,status:()=>status(read()),newSession,claim,record,dashboard,seed,clear,redeem,usesMemory:()=>useMemory};
root.demoFetch=demoFetch;
if(typeof module!=='undefined')module.exports=root.DemoStore;
})(typeof window!=='undefined'?window:globalThis);
