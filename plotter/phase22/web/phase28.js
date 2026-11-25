'use strict';

function kanjiPartStudy(phase='phase28'){
  const relative=phase==='phase29';
  const root=el('section',{class:'card pad exhibit'});
  const methods=select({});
  const writers=select({'':'全筆記者'});
  const anchor=select({'':'方式の既定','0':'0','0.33':'0.33','0.67':'0.67','1':'1'});
  const policy=select({'':'実験で選択',example:'実例',cluster:'クラスタの代表',conditional:'筆記者の条件付き推定'});
  writers.setAttribute('aria-label','筆記者');
  anchor.setAttribute('aria-label','基準座標への依存');
  policy.setAttribute('aria-label','部品形状の学習方式');
  const character=el('input',{maxlength:1,value:'謝',size:3});
  const state=el('p',{class:'status',role:'status'});
  const boards=el('div',{class:'exhibit-ab-grid'});
  const parts=select({});
  parts.disabled=true;
  const details=el('div',{class:'phase28-details'});
  const crop=el('figure',{class:'phase28-crop',hidden:''});
  const sourceImage=el('img',{alt:'学習元の手書き文字領域'});
  const caption=el('figcaption');
  crop.append(sourceImage,caption);
  const info=el('div',{class:'exhibit-ab-grid'});
  info.append(el('div'),crop);
  info.firstChild.append(field('構成要素・筆画',parts),details);
  const text=el('textarea',{rows:3,maxlength:220});
  const direction=select({horizontal:'横書き',vertical:'縦書き'});
  const variation=el('input',{type:'number',min:0,max:3,step:.1,value:0});
  const paragraph=el('div');
  const paragraphStatus=el('p',{class:'status',role:'status'});
  const exports=el('div',{class:'exports phase28-exports'});
  exports.hidden=true;
  let data, result, selectedSvg, output, selection=0;

  const request=()=>({method:methods.value,writer:writers.value||null,
    ...(relative?{anchor:anchor.value===''?null:Number(anchor.value),policy:policy.value||null}:{})});
  function description(n){
    return n.kind==='stroke'?'第'+(n.stroke_indexes[0]+1)+'画':n.element||'構造グループ';
  }
  function highlight(){
    const ticket=++selection;
    crop.hidden=true;
    const n=result?.nodes[Number(parts.value)];
    if(!n)return;
    selectedSvg.querySelector('[data-parts-overlay]')?.remove();
    const layer=sv('g',{'data-parts-overlay':''});
    for(const i of n.stroke_indexes){
      const marked=selectedSvg.querySelectorAll('[data-track="center"]')[i]?.cloneNode();
      if(!marked)continue;
      marked.removeAttribute('data-track');
      marked.setAttribute('stroke','#08766c');
      layer.append(marked);
    }
    const [[x0,y0],[x1,y1]]=n.box;
    layer.append(sv('rect',{x:x0-2,y:y0-2,width:x1-x0+4,height:y1-y0+4,
      stroke:'#08766c','stroke-width':.75,'stroke-dasharray':'3 2',fill:'none'}));
    selectedSvg.append(layer);
    const labels={root:'文字全体',left:'左',right:'右',top:'上',bottom:'下',enclosure:'囲み',
      inside:'内側',middle:'中央',overlap:'重なり'};
    const routes={observed:'同じ構成要素',shape_neighbor:'類似する構成要素',
      decompose:'下位の部品へ分解',deformation_fallback:'階層変位',component:'同じ構成要素',stroke_pattern:'同じ筆画の組み合わせ'};
    const parent=n.parent<0?'なし':description(result.nodes[n.parent]);
    const facts=[
      '親 '+parent+' ／ 配置 '+(labels[n.role]||n.role),
      '同じ部品・画数の観測 '+n.observations+'件',
    ];
    if(n.planned_box){
      const [[left,top],[right,bottom]]=n.planned_box;
      const num=x=>Number(x).toFixed(1);
      facts.push('学習した配置（109単位） 左上 '+[left,top].map(num).join(', ')+
        ' ／ 大きさ '+[right-left,bottom-top].map(num).join(' × '));
    }
    let source=n;
    while(!source.provenance.sample&&source.parent>=0)source=result.nodes[source.parent];
    const trace=source.provenance;
    const process=result.document.glyphs[0][phase];
    if(trace.route)facts.push('生成経路 '+(routes[trace.route]||trace.route));
    if(relative && trace.writer_distinct_characters!==undefined){
      facts.push('指定筆記者の異なる見本文字 '+trace.writer_distinct_characters+'字');
      facts.push('元の部品の縦横比 '+trace.native_aspect.toFixed(2));
    }
    if(relative && process.retained_fraction!==undefined){
      const retained=process.retained_fraction;
      facts.push(retained===0?'構造補正後は階層変位の形状を採用':'構造補正後の保持度 '+Math.round(retained*100)+'%');
    }
    if(trace.sample)facts.push((relative && process.retained_fraction<1?'補正前に参照 ':'形状の参照 ')+
      (source===n?'':description(source)+' 経由 · ')+(trace.writer||''));
    else if(methods.value==='a'||methods.value==='e'||methods.value==='auto')facts.push('学習済みモデルで変形');
    else facts.push('対応する個別の観測なし');
    details.replaceChildren(...facts.map(line=>el('p',{},line)));
    if(trace.sample){
      api(`/api/${phase}/source`,{sample:trace.sample}).then(record=>{
        if(ticket!==selection||!root.isConnected)return;
        sourceImage.src=record.image;
        caption.textContent=[record.character,record.writer,record.license,record.sample].join(' · ');
        crop.hidden=false;
      }).catch(error=>{
        if(ticket===selection)details.append(el('p',{class:'error'},error.message));
      });
    }
  }
  parts.onchange=highlight;
  const inspect=button('漢字を比較',{class:'action'},()=>task(state,async alive=>{
    const info=await api(`/api/${phase}/inspect`,{...request(),character:character.value.trim()});
    if(!alive())return;
    result=info;
    const base=centerSvg(info.baseline);
    selectedSvg=centerSvg(info.document);
    selectedSvg.setAttribute('aria-label','選んだ方式のストローク');
    boards.replaceChildren(panel(data.methods.a,base),panel(data.methods[info.document[phase].method],selectedSvg));
    parts.replaceChildren();
    for(const n of info.nodes){
      const prefix='　'.repeat(n.depth);
      const count=n.kind==='stroke'?'':n.observations?' · '+n.observations+'件':' · 未観測';
      parts.append(el('option',{value:n.id},prefix+description(n)+count));
    }
    parts.disabled=false;
    const available=info.nodes.find(n=>n.provenance.sample);
    parts.value=available?.id??info.nodes.find(n=>n.kind==='component')?.id??0;
    highlight();
  }));
  const render=button('文章を生成',{class:'action'},()=>task(paragraphStatus,async alive=>{
    const response=await api(`/api/${phase}/generate`,{...request(),text:text.value,direction:direction.value,
      variation:Number(variation.value)});
    if(!alive())return;
    output=response.document;
    paragraph.replaceChildren(panel(data.methods[output[phase].method],centerSvg(output)));
    exports.hidden=false;
  }));
  exports.append(button('SVG',{class:'plain'},()=>{
    download(new Blob([serialize(centerSvg(output))],{type:'image/svg+xml'}),phase+'.svg');
  }),button('JSON',{class:'plain'},()=>{
    download(new Blob([JSON.stringify(output,null,2)],{type:'application/json'}),phase+'.json');
  }),button('PNG',{class:'plain'},()=>png(centerSvg(output))));
  const examples=el('div',{class:'exhibit-actions'});
  examples.append(button('複雑な漢字の文章',{class:'plain'},()=>{if(data)text.value=data.complex;}),
    button('礼状',{class:'plain'},()=>{if(data)text.value=data.letter;}),
    el('a',{href:relative?'/phase29/metrics.png':'/phase28/placement.png',target:'_blank',rel:'noopener'},relative?'形状・配置の評価':'配置の前後を比較'),
    el('a',{href:relative?'/phase29/families.png':'/phase28/heldout-comparison.png',target:'_blank',rel:'noopener'},relative?'同じ部品を含む漢字':'取り置き原稿との比較'));
  const controls=el('div',{class:'exhibit-ratings'});
  controls.append(field('常用漢字1字',character),field('生成方式',methods),field('筆記者',writers));
  if(relative)controls.append(field('基準座標への依存',anchor),field('部品形状の学習方式',policy));
  const documentControls=el('div',{class:'exhibit-ratings'});
  documentControls.append(field('書字方向',direction),field('揺らぎ',variation));
  root.append(el('h2',{},relative?'筆記者ごとの部品と配置':'漢字を構成する部品'),controls,inspect,state,boards,info,
    el('h2',{},'文章で比べる'),field('文章',text),documentControls,examples,render,paragraphStatus,paragraph,exports);
  workspace.append(root);
  inspect.disabled=render.disabled=true;
  api(`/${phase}/library`).then(library=>{
    if(!root.isConnected)return;
    data=library;
    for(const [id,label] of Object.entries(library.methods))methods.append(el('option',{value:id},label));
    for(const key of library.writers)writers.append(el('option',{value:key},key));
    text.value=library.letter;
    methods.value=relative?'e':'d';
    inspect.disabled=render.disabled=false;
    inspect.click();
  }).catch(error=>status(state,error.message,true));
}
