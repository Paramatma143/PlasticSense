export const SIZE = 640;
export const CLASSES = [
  {code:'PET', name:'Polyethylene terephthalate', route:'Mechanical', bin:2, base:5, rate:250},
  {code:'HDPE', name:'High-density polyethylene', route:'Mechanical', bin:2, base:6, rate:280},
  {code:'PVC', name:'Polyvinyl chloride', route:'Chemical', bin:1, base:2, rate:80},
  {code:'LDPE', name:'Low-density polyethylene', route:'Chemical', bin:1, base:3, rate:150},
  {code:'PP', name:'Polypropylene', route:'Mechanical', bin:2, base:4.5, rate:220},
  {code:'PS', name:'Polystyrene', route:'Chemical', bin:1, base:2.5, rate:100}
];
const round = n => Math.round((n + Number.EPSILON)*100)/100;
export function reward(classId, grams) {
  const c = CLASSES[classId];
  if (!c || !Number.isFinite(grams) || grams <= 0 || grams > 5000) return null;
  const points = round(c.base + grams / 1000 * c.rate);
  return {points, rupees:round(points/10)};
}
export function geometry(width,height,size=SIZE) {
  if (!(width>0 && height>0)) throw Error('Image has invalid dimensions.');
  const scale = Math.min(size/width,size/height);
  const w=Math.round(width*scale), h=Math.round(height*scale);
  return {scale,w,h,left:Math.floor((size-w)/2),top:Math.floor((size-h)/2),width,height};
}
export function iou(a,b) {
  const overlap=Math.max(0, Math.min(a.x2,b.x2)-Math.max(a.x1,b.x1))*Math.max(0,Math.min(a.y2,b.y2)-Math.max(a.y1,b.y1));
  const total=(a.x2-a.x1)*(a.y2-a.y1)+(b.x2-b.x1)*(b.y2-b.y1)-overlap;
  return total>0?overlap/total:0;
}
export function decode(data,dims,g,conf=.35,nms=.45) {
  if (dims.length!==3 || dims[0]!==1 || dims[1]!==10 || dims[2]!==8400 || data.length!==84000)
    throw Error('Unexpected model output: expected [1, 10, 8400]. Check the exported model.');
  const n=dims[2], boxes=[];
  const clip=(v,max)=>Math.max(0,Math.min(v,max));
  for(let i=0;i<n;i++) {
    let score=-Infinity, classId=-1;
    for(let k=0;k<6;k++) {
      const p=data[(k+4)*n+i];
      if(p>score){score=p;classId=k;}
    }
    if(!Number.isFinite(score)||score<conf||score>1.00001) continue;
    const x=data[i],y=data[n+i],w=data[2*n+i],h=data[3*n+i];
    if(![x,y,w,h].every(Number.isFinite)||w<=0||h<=0) continue;
    const box={classId,score,x1:clip((x-w/2-g.left)/g.scale,g.width),y1:clip((y-h/2-g.top)/g.scale,g.height),x2:clip((x+w/2-g.left)/g.scale,g.width),y2:clip((y+h/2-g.top)/g.scale,g.height)};
    if(box.x2>box.x1&&box.y2>box.y1) boxes.push(box);
  }
  boxes.sort((a,b)=>b.score-a.score);
  const kept=[];
  for(const box of boxes.slice(0,3000)) {
    if(!kept.some(k=>k.classId===box.classId&&iou(k,box)>nms)) kept.push(box);
    if(kept.length>=100) break;
  }
  return kept;
}
export function preprocess(source,width,height) {
  const g=geometry(width,height);
  const c=document.createElement('canvas'); c.width=c.height=SIZE;
  const ctx=c.getContext('2d',{willReadFrequently:true});
  ctx.fillStyle='rgb(114,114,114)';ctx.fillRect(0,0,SIZE,SIZE);
  ctx.drawImage(source,g.left,g.top,g.w,g.h);
  const rgba=ctx.getImageData(0,0,SIZE,SIZE).data;
  const p=SIZE*SIZE, data=new Float32Array(p*3);
  for(let i=0;i<p;i++){data[i]=rgba[i*4]/255;data[p+i]=rgba[i*4+1]/255;data[2*p+i]=rgba[i*4+2]/255;}
  return {data,g};
}
