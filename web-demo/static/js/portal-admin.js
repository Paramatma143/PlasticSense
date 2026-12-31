/* Original QR panel, adapted to same-origin browser-local demo sessions. */
document.addEventListener('DOMContentLoaded',()=>{
 const $=id=>document.getElementById(id);
 const qr=$('machine-qr'),link=$('machine-portal-link'),copy=$('btn-copy-portal-link'),fresh=$('btn-new-machine-qr');
 if(!qr)return;
 let lastCode='',url='';
 function render(){
  const s=DemoStore.status(),wallet=DemoStore.summary();
  if(!s){DemoStore.newSession();return render();}
  if(s.code!==lastCode){
   lastCode=s.code;url=new URL('./scan.html?code='+s.code,location.href).href;
   qr.replaceChildren();
   try{
    const q=qrcode(0,'M');q.addData(url);q.make();qr.innerHTML=q.createSvgTag({cellSize:4,margin:4,scalable:true});
    const svg=qr.querySelector('svg');if(svg){svg.setAttribute('width','100%');svg.setAttribute('height','100%');svg.setAttribute('role','img');svg.setAttribute('aria-label','Browser-local demo session QR');}
   }catch(e){const a=document.createElement('a');a.href=url;a.textContent='Open demo session';qr.appendChild(a);}
   link.href=url;$('incentive-url').textContent=url;
  }
  const seconds=Math.max(0,s.expires_at-Math.floor(Date.now()/1000));
  $('machine-session-code').textContent=s.code;
  $('machine-session-timer').textContent=String(Math.floor(seconds/60)).padStart(2,'0')+':'+String(seconds%60).padStart(2,'0');
  $('machine-session-expires').textContent=new Date(s.expires_at*1000).toLocaleTimeString();
  const st=$('machine-session-status');
  st.textContent={active:'Waiting for customer',claimed:'Linked: Demo Customer',completed:'Demo deposit credited',expired:'Expired'}[s.status];
  st.className='badge '+(['claimed','completed'].includes(s.status)?'badge-success':s.status==='expired'?'badge-warning':'badge-info');
  fresh.disabled=s.status==='claimed';
  fresh.title=fresh.disabled?'Complete the linked deposit or wait until the session expires.':'';
  $('incentive-customer').textContent=s.status==='claimed'?'Demo Customer':'Waiting for a link';
  $('incentive-points').textContent=wallet.points.toFixed(2)+' pts';
  $('incentive-latest').textContent=wallet.deposits.length?'+'+wallet.deposits[0].points_awarded.toFixed(2)+' pts ('+wallet.deposits[0].polymer_code+')':'No credited deposit yet';
  $('incentive-totals').textContent=wallet.deposits.reduce((a,r)=>a+r.points_awarded,0).toFixed(2);
  if(!$('incentive-redemptions').firstChild){const a=document.createElement('a');a.href='./portal.html';a.className='btn-secondary btn-portal-link';a.textContent='View demo wallet';$('incentive-redemptions').appendChild(a);}
  if(DemoStore.usesMemory()){
   $('incentive-url').textContent='Browser storage unavailable. Same-browser tab linking is disabled; enable local storage to test QR rewards.';
  }
 }
 fresh.addEventListener('click',()=>{DemoStore.newSession(true);render();});
 copy.addEventListener('click',async()=>{
  if(!url)return;
  try{await navigator.clipboard.writeText(url);copy.textContent='Copied!';setTimeout(()=>copy.textContent='Copy Portal Link',1200);}catch{prompt('Copy the demo portal link:',url);}
 });
 window.addEventListener('storage',render);
 window.addEventListener('plasticsense-demo-change',render);
 if(!DemoStore.status())DemoStore.newSession();
 render();setInterval(render,1000);
});
