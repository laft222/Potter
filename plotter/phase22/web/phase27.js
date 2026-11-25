'use strict';

function handwritingStudy(){
  const root=el('section',{class:'card pad exhibit'});
  root.append(el('h2',{},'実際の手書きと生成結果を比べる'));
  const text=el('textarea',{maxlength:220,rows:4,'aria-label':'比較する文章'});
  const originals=el('details');
  originals.open=true;
  originals.append(el('summary',{},'比較原稿'),
    el('img',{src:'/phase27/original.png',alt:'実際の手書き原稿、IngCrowd'}));
  const attribution=el('p',{},'IngCrowd / CC BY-NC 4.0');
  const audit=el('a',{href:'/phase27/comparison.png',target:'_blank',rel:'noopener'},'原稿から生成までの工程比較');
  originals.append(attribution,audit);
  const methods=el('div',{class:'exhibit-ratings'});
  const left=select({});
  const right=select({});
  const direction=select({horizontal:'横書き',vertical:'縦書き'});
  const guard=el('input',{type:'checkbox'});
  const layout=el('input',{type:'checkbox',checked:''});
  const variation=el('input',{type:'number',min:0,max:3,step:.05,value:0});
  const seed=el('input',{type:'number',min:0,max:4294967295});
  methods.append(field('方式 1',left),field('方式 2',right),field('書字方向',direction),
    field('シード',seed),field('揺らぎ',variation),field('構造補正',guard),field('学習した配置',layout));
  const statusLine=el('p',{role:'status',class:'status'});
  const boards=el('div',{class:'exhibit-ab-grid'});
  const scoreCard=el('div',{hidden:''});
  const ratings=el('div',{class:'exhibit-ratings'});
  const vote={};
  const verdict=el('p',{role:'status'});
  const store='plotter.phase27.ratings.v1';
  let comparison=null,data=null;
  function saved(){
    try{return JSON.parse(localStorage.getItem(store)||'[]');}
    catch(_){return [];}
  }
  const same=button('原稿と同じ文',{class:'plain'},()=>{if(data)text.value=data.text;});
  const letter=button('別の礼状',{class:'plain'},()=>{if(data)text.value=data.letter;});
  const actions=el('div',{class:'exhibit-actions'});
  const run=button('A/Bで比べる',{class:'action'},()=>task(statusLine,async ok=>{
    const payload={text:text.value,left:left.value,right:right.value,direction:direction.value,
      seed:Number(seed.value),variation:Number(variation.value),guard:guard.checked,layout:layout.checked};
    const result=await api('/api/phase27/compare',payload);
    if(!ok())return;
    const order=(crypto.getRandomValues(new Uint8Array(1))[0]&1)?['right','left']:['left','right'];
    const docs=order.map(k=>result[k]);
    const types=order.map(k=>payload[k]);
    const [width,height]=docs[0].coordinate_system.size.map((v,i)=>Math.max(v,docs[1].coordinate_system.size[i]));
    boards.replaceChildren();
    docs.forEach((doc,i)=>{
      const svg=centerSvg(doc);
      svg.querySelector('metadata')?.remove();
      for(const [k,v] of Object.entries({viewBox:`0 0 ${width} ${height}`,width,height,
        'aria-label':'比較 '+(i?'B':'A')}))svg.setAttribute(k,v);
      svg.querySelector('rect').setAttribute('width',width);svg.querySelector('rect').setAttribute('height',height);
      boards.append(panel(i?'B':'A',svg));
    });
    comparison={payload,types,docs,model_sha256:result.model_sha256,reference:payload.text===data.text};
    for(const x of Object.values(vote))x.value='';
    verdict.replaceChildren();
    scoreCard.hidden=false;
    status(statusLine,'');
  }));
  run.disabled=true;
  actions.append(run,same,letter);
  for(const [key,label] of Object.entries({beauty:'綺麗さ',naturality:'自然さ',readability:'可読性',fidelity:'本人の筆跡への忠実度'})){
    const input=select({'':'選択してください',a:'A',b:'B',tie:'同程度',undecidable:'評価保留'});
    input.setAttribute('aria-label',label);
    ratings.append(field(label,input));vote[key]=input;
  }
  const files=el('div',{class:'exports'});
  const save=button('評価を端末に保存',{class:'action'},()=>{
    if(!comparison || comparison.saved)return;
    const prefs=Object.fromEntries(Object.entries(vote).map(([k,x])=>[k,x.value]));
    if(Object.values(prefs).some(x=>!x)){verdict.textContent='すべての評価項目を選んでください。';return;}
    const {docs,...record}=comparison;
    try{localStorage.setItem(store,JSON.stringify([...saved(),{...record,prefs,recorded:new Date().toISOString()}]));}
    catch(_){verdict.textContent='端末に保存できません。';return;}
    comparison.saved=true;
    const tally=docs.map((doc,i)=>{
      const name=data.methods[comparison.types[i]];
      const known=doc.glyphs.filter(r=>r.phase27?.route==='observed').length;
      return (i?'B':'A')+' '+name+(known?' · 原稿由来 '+known+'字':'');
    });
    verdict.textContent='保存しました。'+tally.join(' ／ ');
    files.hidden=false;
  });
  for(const [i,id] of ['A','B'].entries()){
    files.append(button(id+' SVG',{class:'plain'},()=>{
      if(comparison)download(new Blob([serialize(centerSvg(comparison.docs[i]))],{type:'image/svg+xml'}),'phase27-'+id+'.svg');
    }),button(id+' JSON',{class:'plain'},()=>{
      if(comparison)download(new Blob([JSON.stringify(comparison.docs[i],null,2)],{type:'application/json'}),'phase27-'+id+'.json');
    }),button(id+' PNG',{class:'plain'},()=>{if(comparison)png(centerSvg(comparison.docs[i]));}));
  }
  const exportVotes=button('評価JSONを保存',{class:'plain'},()=>download(new Blob([JSON.stringify(saved(),null,2)],
    {type:'application/json'}),'phase27-ratings.json'));
  scoreCard.append(el('p',{},'別の文章を使った場合、本人への忠実度は「評価保留」を選べます。'),
    ratings,save,exportVotes,verdict,files);
  files.hidden=false;
  root.append(originals,field('文章',text),methods,actions,statusLine,boards,scoreCard);workspace.append(root);
  api('/phase27/library').then(result=>{
    if(!root.isConnected)return;
    data=result;seed.value=data.seed;text.value=data.text;
    for(const [k,v] of Object.entries(data.methods)){left.append(el('option',{value:k},v));right.append(el('option',{value:k},v));}
    left.value='a';right.value='auto';run.disabled=false;run.click();
  }).catch(e=>status(statusLine,e.message,true));
}
