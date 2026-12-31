import {test} from 'node:test';
import assert from 'node:assert/strict';
import {createRequire} from 'node:module';
import {CLASSES,reward} from './detector.mjs';
const require=createRequire(import.meta.url);
const map=new Map();
globalThis.window={localStorage:{getItem:k=>map.get(k)||null,setItem:(k,v)=>map.set(k,v)},location:{href:'https://example.test/PlasticSense/index.html'}};
const s=require('./static/js/demo-store.js');
test('rates, route policy and decoder class mapping match all six classes',()=>{
 for(let i=0;i<6;i++){
  assert.equal(s.classes[i].code,CLASSES[i].code);
  assert.equal(s.classes[i].bin,CLASSES[i].bin);
  assert.equal(s.rate(i,1000).points,reward(i,1000).points);
 }
});
test('QR claim, deposit, one-credit session and idempotent redemption',async()=>{
 s.clear();const qr=s.newSession();
 assert.equal(qr.status,'active');
 const resp=await window.demoFetch('/api/machine/session',{method:'POST'});
 assert.equal((await resp.json()).claim_url,'https://example.test/PlasticSense/scan.html?code='+qr.code);
 s.claim(qr.code);
 const r=s.record({classId:0,score:.92,token:'test-one'},1000);
 assert.equal(r.customer_points,255);assert.equal(r.credited,true);assert.equal(s.status().status,'completed');
 assert.equal(s.summary().points,255);
 assert.throws(()=>s.record({classId:0,score:.92,token:'test-one'},1000));
 assert.throws(()=>s.claim(qr.code));
 assert.equal(s.record({classId:1,score:.9,token:'test-two'},100).credited,false);
 assert.equal(s.summary().points,255);
 const voucher=s.redeem('same-key');assert.equal(s.summary().points,155);
 assert.equal(s.redeem('same-key').redemption_id,voucher.redemption_id);
 assert.equal(s.summary().points,155);
 assert.equal(s.dashboard().summary.total_weight_kg,1.1);
});
test('invalid weight or low confidence rejected; seeds not credited; reset works',()=>{
 s.clear();assert.throws(()=>s.record({classId:1,score:.9},0));
 assert.throws(()=>s.record({classId:1,score:.2},100));assert.throws(()=>s.redeem('no-balance'));
 s.seed();s.seed();assert.equal(s.dashboard().history.length,6);assert.equal(s.summary().points,0);
 s.clear();assert.equal(s.dashboard().history.length,0);
});
