// Inference only. Mirrors BabiModel.forward_demo in notebooks/quang_demo.ipynb.
const data=/*WEIGHTS*/;
for(const weights of data.models){
  for(const [k,v] of Object.entries(weights)){
    weights[k]=new Float32Array(Uint8Array.from(atob(v),c=>c.charCodeAt(0)).buffer);
  }
}
const D=128, dk=32;
function softmax(v){
  const max=Math.max(...v), exp=v.map(x=>Math.exp(x-max));
  const sum=exp.reduce((a,b)=>a+b,0);
  return exp.map(x=>x/sum);
}
function add(x,y){return x.map((v,i)=>v+y[i])}
function inference(sentences,id){
  const W=data.models[id], L=sentences.length;
  function norm(x,name){
    const mean=x.reduce((a,b)=>a+b,0)/D;
    const scale=1/Math.sqrt(1e-5+x.reduce((a,b)=>a+(b-mean)**2,0)/D);
    const w=W[name+'.weight'], b=W[name+'.bias'];
    return x.map((v,i)=>(v-mean)*scale*w[i]+b[i]);
  }
  function linear(x,name){
    const w=W[name+'.weight'],b=W[name+'.bias'],out=new Float64Array(w.length/x.length);
    for(let i=0,k=0;i<out.length;i++){
      let s=b?b[i]:0;
      for(let j=0;j<x.length;j++)s+=w[k++]*x[j];
      out[i]=s;
    }
    return out;
  }
  function block(x,name){
    const z=x.map(row=>norm(row,name+'.ln1'));
    const [Q,K,V]=['q','k','v'].map(a=>z.map(row=>linear(row,name+'.att.'+a)));
    return x.map((row,s)=>{
      const merged=new Float64Array(D);
      for(let h=0;h<D;h+=dk){
        const scores=K.map(key=>{
          let sum=0;
          for(let j=h;j<h+dk;j++)sum+=Q[s][j]*key[j];
          return sum/Math.sqrt(dk);
        });
        const p=softmax(scores);
        for(let j=h;j<h+dk;j++)for(let r=0;r<L;r++)merged[j]+=p[r]*V[r][j];
      }
      const a=add(row,linear(merged,name+'.att.o'));
      const ff=linear(norm(a,name+'.ln2'),name+'.ff.0').map(v=>Math.max(0,v));
      return add(a,linear(ff,name+'.ff.3'));
    });
  }
  let x=sentences.map((sentence,s)=>{
    const ids=sentence.toLowerCase().match(/[a-z0-9]+|[?.!]/g).map(t=>data.vocab[t]??1);
    const offset=s===L-1?D:0;
    return Float64Array.from({length:D},(_,k)=>{
      let v=W['encoder.type_emb.weight'][offset+k];
      ids.forEach((word,j)=>{
        const p=(j+1)/ids.length;
        v+=W['encoder.emb.weight'][word*D+k]*((1-p)-(k+1)/D*(1-2*p));
      });
      return v;
    });
  });
  const pos=x.map((_,s)=>Float64Array.from({length:D},(_,k)=>{
    const theta=s*Math.exp(-(k%64)*Math.log(1e4)/63);
    return k<64?Math.sin(theta):Math.cos(theta);
  }));
  const steps=Array(L).fill(0),rem=Array(L).fill(0),halt=Array(L).fill(0);
  if(id===0){
    x=x.map((r,i)=>add(r,pos[i]));
    for(let t=0;t<2;t++)x=block(x,'layers.'+t);
  }else{
    const acc=x.map(()=>new Float64Array(D));
    for(let t=0;t<8;t++){
      if(id===2 && halt.every(v=>v>=.99))break;
      const a=id===2?x.map((r,i)=>{
        if(halt[i]>=.99)return 0;
        steps[i]++;
        const p=1/(1+Math.exp(-linear(r,'halt')[0]));
        const w=t===7||halt[i]+p>.99?(rem[i]=1-halt[i]):p;
        halt[i]+=w;
        return w;
      }):null;
      x=block(x.map((r,i)=>r.map((v,k)=>v+pos[i][k]+W['step_emb.weight'][D*t+k])),'layer');
      if(a)x.forEach((r,i)=>r.forEach((v,k)=>acc[i][k]+=a[i]*v));
    }
    if(id===2)x=acc;
  }
  const p=softmax(linear(norm(x[L-1],'ln_out'),'head')),best=Math.max(...p);
  return {answer:data.answers[p.indexOf(best)],prob:best,steps:steps[L-1],cost:steps[L-1]+rem[L-1]};
}
