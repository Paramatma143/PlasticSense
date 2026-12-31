import {test} from 'node:test';
import assert from 'node:assert/strict';
import {geometry,decode,reward,CLASSES,iou} from './detector.mjs';
const n=8400,dims=[1,10,n];
function tensor(rows){
 const t=new Float32Array(n*10);
 rows.forEach(([x,y,w,h,cl,p],i)=>{[x,y,w,h].forEach((v,k)=>t[k*n+i]=v);t[(cl+4)*n+i]=p;});
 return t;
}
test('letterbox geometry for landscape and portrait',()=>{
 assert.deepEqual(geometry(1280,720),{scale:.5,w:640,h:360,left:0,top:140,width:1280,height:720});
 assert.equal(geometry(720,1280).left,140);
});
test('correct class, confidence, and unpadded source coordinates',()=>{
 const boxes=decode(tensor([[320,320,100,100,4,.9]]),dims,geometry(1280,720));
 assert.equal(boxes.length,1);assert.equal(boxes[0].classId,4);
 assert.deepEqual([boxes[0].x1,boxes[0].y1,boxes[0].x2,boxes[0].y2],[540,260,740,460]);
});
test('class-aware NMS suppresses overlapping same-class predictions',()=>{
 const boxes=decode(tensor([[320,320,100,100,0,.9],[322,322,100,100,0,.8],[320,320,100,100,1,.7],[100,100,20,20,2,.3]]),dims,geometry(640,640));
 assert.deepEqual(boxes.map(b=>b.classId),[0,1]);assert(iou(boxes[0],boxes[1])===1);
});
test('no detection and invalid shape',()=>{
 assert.deepEqual(decode(tensor([[320,320,100,100,1,.2]]),dims,geometry(640,640)),[]);
 assert.throws(()=>decode([], [1,8400,10],geometry(640,640)));
});
test('all six class rate cards and routes',()=>{
 assert.deepEqual(CLASSES.map(c=>c.code),['PET','HDPE','PVC','LDPE','PP','PS']);
 assert.deepEqual(CLASSES.map(c=>c.bin),[2,2,1,1,2,1]);
 assert.deepEqual(CLASSES.map((_,i)=>reward(i,1000).points),[255,286,82,153,224.5,102.5]);
 assert.deepEqual(reward(0,100),{points:30,rupees:3});
 assert.equal(reward(1,0),null);assert.equal(reward(0,5001),null);assert.equal(reward(9,100),null);
});
