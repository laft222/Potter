'use strict';

function exhibition() {
  const areas = {whole:'全体形状',stroke:'筆画',component:'構成要素',space:'内部余白',
    marks:'濁点・半濁点',script:'字種',layout:'字間・行',rhythm:'揺らぎの相関'};
  const examples = {
    letter:'先日はお時間をいただき、ありがとうございました。\nまたお会いできる日を楽しみにしております。',
    everyday:'駅でお茶を買ってから、ゆっくり歩いて帰ります。',
    marks:'パーティーで、チョコレートとぶどうを配った。',
    mix:'11月24日 14:30　Room B2に集合。\n資料はA4で2枚です。',
    unseen:'感謝の気持ちを込めて、お礼を申し上げます。'
  };
  const root = el('section',{class:'exhibit'});
  const header = el('header',{class:'exhibit-head'});
  header.append(el('h2',{},'手書きの筆画を比べる'),
    el('p',{},'手書き原稿から形や配置を学習し、一画ずつBézier曲線で生成します。任意の文章で筆順や変形を確かめられます。'));
  const layout = el('div',{class:'layout'});
  const options = el('form',{class:'card pad exhibit-controls'});
  options.onsubmit = e=>e.preventDefault();
  const right = el('div');
  const text = el('textarea',{maxlength:220,rows:4,'aria-label':'展示する文章'});
  text.value=examples.letter;
  const fixture=select({letter:'お礼状',everyday:'日常文',marks:'濁音と小書き',mix:'英数字',unseen:'未学習文字'});
  fixture.onchange=()=>{text.value=examples[fixture.value];};
  const preset=select({});
  const engine=select({refined:'Phase 2.6 改善方式',legacy:'Phase 2.5 従来方式'});
  const direction=select({horizontal:'横書き',vertical:'縦書き（配置は推定）'});
  const seed=el('input',{type:'number',min:0,max:4294967295,value:22626});
  const fields=el('div',{class:'duo'});
  fields.append(field('方式',engine),field('書字方向',direction));
  const range={};
  for (const [key,label,max,value] of [
    ['strength','スタイル強度',1.7,.8],['placement','文章配置',1,1],
    ['variation','揺らぎ',3,.35],['neatness','構造補正',1,1]
  ]) {
    range[key]=el('input',{type:'range',min:0,max,step:.05,value});
  }
  options.append(el('h3',{},'文章と筆跡'),field('例文',fixture),field('文章',text),
    field('筆跡プリセット',preset),fields,field('シード',seed));
  for (const [key,label] of Object.entries({strength:'スタイル強度',placement:'文章配置',variation:'揺らぎ',neatness:'構造補正'})) {
    const wrap=el('div',{class:'exhibit-range'});
    const val=el('output',{},range[key].value);
    range[key].oninput=()=>{val.value=range[key].value;};
    range[key].addEventListener('change',()=>{val.value=range[key].value;});
    wrap.append(range[key],val);options.append(field(label,wrap));
  }
  const mixing=el('details');
  const enable=el('input',{type:'checkbox'});
  const first=select({}), second=select({});
  const mixFields=el('div');
  const ratios={};
  mixing.append(el('summary',{},'筆跡特徴を組み合わせる'),field('合成を使う',enable),
    field('筆記者 A',first),field('筆記者 B',second),mixFields);
  for(const [group,label] of Object.entries(areas)){
    const input=el('input',{type:'range',min:0,max:1,step:.05,value:.5,
      'aria-label':label+'の筆記者Bの割合'});
    ratios[group]=input;
    mixFields.append(field(label,input));
  }
  options.append(mixing);
  const actions=el('div',{class:'exhibit-actions'});
  options.append(actions);
  const message=el('div',{role:'status',class:'status exhibit-status'});
  right.append(message);
  const board=player(right,'pure',payload=>api('/api/phase26/motion',payload));
  activePlayer=board;

  const sourceCard=el('details',{class:'card pad exhibit-source'});
  const sourceList=el('div',{class:'exhibit-source-grid'});
  sourceCard.append(el('summary',{},'学習元の原稿と学習済み文字'),sourceList);
  right.append(sourceCard);
  const comparison=el('section',{class:'card pad exhibit-compare',hidden:''});
  const compTitle=el('h3',{},'同じ条件のA/B比較');
  const boards=el('div',{class:'exhibit-ab-grid'});
  const dimensions={beauty:'綺麗さ',naturalness:'自然さ',readability:'可読性',consistency:'筆跡の統一感'};
  const ratings=el('div',{class:'exhibit-ratings'});
  const selections={};
  for (const [key,label] of Object.entries(dimensions)){
    selections[key]=select({'':'評価する',a:'A',b:'B',tie:'同程度'});
    selections[key].setAttribute('aria-label',label);
    ratings.append(field(label,selections[key]));
  }
  const results=el('p',{role:'status'});
  const recordsKey='plotter.phase26.ratings.v1';
  let library, lastComparison, baselineModes;
  function records(){
    try {return JSON.parse(localStorage.getItem(recordsKey)||'[]');}
    catch (_) {return [];}
  }
  function payload(){
    const request={text:text.value,seed:Number(seed.value),preset:preset.value,
      method:engine.value,direction:direction.value};
    for(const [k,input] of Object.entries(range))request[k]=Number(input.value);
    if(enable.checked){
      request.recipe={};
      for(const [group,input] of Object.entries(ratios)){
        const ratio=Number(input.value);
        request.recipe[group]=first.value===second.value?{[first.value]:1}:
          {[first.value]:1-ratio,[second.value]:ratio};
      }
    }
    return request;
  }
  function updateSources(doc,request){
    const groups=request.recipe||library.presets[request.preset].recipe;
    const sources=[...new Set(Object.values(groups).flatMap(w=>Object.keys(w).filter(k=>w[k]>0)))];
    sourceList.replaceChildren();
    if(!sources.length){
      sourceList.append(el('p',{},'基準プリセットは比較用の基準字形を使います。'));
      return;
    }
    for(const writer of sources){
      const output=el('figure');
      const source=library.writers[writer];
      output.append(el('img',{src:'/phase26/source/'+writer,alt:'学習元 '+writer,loading:'lazy'}),
        el('figcaption',{},writer+' · '+source.license));
      const active=Object.entries(groups).filter(([,w])=>w[writer]>0)
        .map(([group,w])=>areas[group]+' '+Math.round(w[writer]*100)+'%');
      const text=el('p',{},active.join(' · '));
      const unseen=[...new Set(doc.glyphs.filter(g=>g.phase25_writer_training?.[writer]==='unseen')
                                 .map(g=>g.character))].join('');
      output.append(text,el('p',{},unseen?'未学習文字 '+unseen:''));
      sourceList.append(output);
    }
  }
  function usePreset(){
    const active=library.presets[preset.value];
    range.strength.value=active.strength;
    range.neatness.value=active.neatness;
    for(const key of ['strength','neatness'])range[key].dispatchEvent(new Event('change'));
  }
  async function run(again=false){
    const request=payload();
    if (again) {
      const char=[...text.value.normalize('NFC')].find(c=>c.trim());
      if(!char){status(message,'反復する文字を入力してください。',true);return;}
      request.text=char.repeat(24);
      request.columns=12;
    }
    comparison.hidden=true;
    await task(message,async ok=>{
      const data=await api('/api/phase26/generate',request);
      if(!ok())return;
      await board.set(data,request,ok);
      updateSources(data.document,request);
      const shape=data.document.phase26?.geometry;
      status(message,`${data.seconds.toFixed(2)} 秒 · ${data.document.glyphs.length}字${shape?` · 継ぎ目を調整した筆画 ${shape.repaired_strokes}`:''}`);
    });
  }
  const compare=button('A/Bで比べる',{class:'plain'},()=>task(message,async ok=>{
    const request=payload();
    const data=await api('/api/phase26/compare',request);
    if(!ok())return;
    baselineModes=(crypto.getRandomValues(new Uint8Array(1))[0]%2)?['legacy','refined']:['refined','legacy'];
    lastComparison={request,seconds:data.seconds,model_sha256:library.model_sha256,
      baseline_model_sha256:data.legacy.model_sha256,writer_profiles:data.legacy.phase25?.recipe};
    const [a,b]=baselineModes.map(k=>data[k]);
    const [width,height]=a.coordinate_system.size.map((v,i)=>Math.max(v,b.coordinate_system.size[i]));
    boards.replaceChildren();
    [a,b].forEach((doc,i)=>{
      const svg=centerSvg(doc);
      svg.querySelector('metadata')?.remove();
      svg.setAttribute('aria-label','比較 '+(i?'B':'A'));
      svg.setAttribute('viewBox',`0 0 ${width} ${height}`);
      svg.setAttribute('width',width);svg.setAttribute('height',height);
      Object.entries({width,height}).forEach(([k,v])=>svg.querySelector('rect').setAttribute(k,v));
      boards.append(panel(i?'B':'A',svg));
    });
    for(const select of Object.values(selections))select.value='';
    results.textContent='';
    comparison.hidden=false;
    comparison.scrollIntoView({block:'nearest'});
  }));
  const save=button('評価を端末に保存',{class:'action'},()=>{
    if(!lastComparison)return;
    const chosen=Object.fromEntries(Object.entries(selections).map(([k,x])=>[k,x.value]));
    if(Object.values(chosen).some(v=>!v)){
      results.textContent='すべての項目を選択してください。';return;
    }
    const record={...lastComparison,order:baselineModes,votes:chosen,recorded_at:new Date().toISOString()};
    try{localStorage.setItem(recordsKey,JSON.stringify([...records(),record]));}
    catch(_){results.textContent='端末に保存できません。';return;}
    results.textContent='保存しました。'+baselineModes.map((k,i)=>`${i?'B':'A'}は ${k==='legacy'?'Phase 2.5':'Phase 2.6'}`).join(' ／ ');
    lastComparison=null;
  });
  const saveJson=button('評価JSONを保存',{class:'plain'},()=>{
    download(new Blob([JSON.stringify(records(),null,2)],{type:'application/json'}),'plotter-ab-ratings.json');
  });
  const ratingActions=el('div',{class:'exhibit-actions'});ratingActions.append(save,saveJson);
  comparison.append(compTitle,boards,ratings,ratingActions,results);
  root.append(header,layout,comparison);layout.append(options,right);workspace.append(root);
  const make=button('筆画を生成',{class:'action'},()=>run());
  const repeat=button('先頭の文字を24回',{class:'plain'},()=>run(true));
  for(const b of [make,compare,repeat]){b.disabled=true;actions.append(b);}
  api('/phase26/library').then(data=>{
    if(!root.isConnected)return;
    library=data;seed.value=data.seed;
    for(const [id,p] of Object.entries(data.presets))preset.append(el('option',{value:id},p.label));
    for(const id of Object.keys(data.writers)){
      first.append(el('option',{value:id},id));second.append(el('option',{value:id},id));
    }
    second.selectedIndex=1;
    preset.value='letter';preset.onchange=usePreset;usePreset();
    for(const b of [make,compare,repeat])b.disabled=false;
    run();
  }).catch(error=>status(message,error.message,true));
}
