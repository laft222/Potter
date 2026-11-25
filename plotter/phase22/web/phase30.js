'use strict';

const analysisStages = {
  reference:'KanjiVG', estimated:'中心軌跡推定', refit:'原稿への再適合',
  hierarchical:'A 階層変位', legacy_parts:'B 従来の部品生成',
  writer_shape:'C 筆記者別の部品形状', relative_layout:'D 相対配置',
  unanchored_parts:'E アンカーなしの部品生成', pre_repair:'F 構造補正前', repaired:'F 構造補正後',
  single_example_pre:'単一実例（補正前）', single_example:'単一実例',
  isotropic_pre:'等方拡縮（補正前）', isotropic:'等方拡縮',
  native_donor:'実例の推定軌跡', normalized_donor:'元の正規化部品', aggregated:'集約形状', placed_points:'配置直後',
  hierarchical_grid:'A 等間隔', hierarchical_learned:'A 学習配置',
  repaired_grid:'F 等間隔', repaired_learned:'F 学習配置'
};
const analysisNumber = n => Number.isFinite(n) ? n.toFixed(3) : '—';

function analysisSvg(name, paths, {view, highlight, box, skeleton}={}){
  const points=paths.flat().concat(skeleton||[],box||[]);
  if(!view && points.length){
    const xs=points.map(p=>p[0]), ys=points.map(p=>p[1]);
    const lo=[Math.min(...xs),Math.min(...ys)],hi=[Math.max(...xs),Math.max(...ys)];
    const pad=Math.max(hi[0]-lo[0],hi[1]-lo[1],.01)*.07;
    view=[lo[0]-pad,lo[1]-pad,hi[0]-lo[0]+2*pad,hi[1]-lo[1]+2*pad];
  }
  const svg=sv('svg',{viewBox:(view||[0,0,109,109]).join(' '),role:'img','aria-label':name});
  const scale=Math.max(view?.[2]||109, view?.[3]||109);
  if(skeleton){
    for(const [x,y] of skeleton)svg.append(sv('circle',{cx:x,cy:y,r:scale*.006,fill:'#838e91'}));
  }
  if(box){
    const [a,b]=box;
    svg.append(sv('rect',{x:a[0],y:a[1],width:b[0]-a[0],height:b[1]-a[1],fill:'none',
      stroke:'#058373','stroke-width':scale*.008,'stroke-dasharray':`${scale*.026} ${scale*.018}`}));
  }
  paths.forEach((stroke,i)=>{
    const active=highlight?.includes(i);
    svg.append(sv('polyline',{points:stroke.map(p=>p.join(',')).join(' '),fill:'none',
      stroke:active?'#037568':'#202f35',opacity:highlight && !active ? 0.32 : 1,
      'stroke-width':scale*.018,'stroke-linecap':'round','stroke-linejoin':'round'}));
  });
  return svg;
}

function analysisTile(label,node){
  const f=el('figure',{class:'analysis-tile'});
  f.append(node,el('figcaption',{},label));
  return f;
}

function analysisTable(rows, columns){
  const outer=el('div',{class:'analysis-scroll'}), table=el('table');
  const head=el('thead'), header=el('tr'), body=el('tbody');
  columns.forEach(([label])=>header.append(el('th',{scope:'col'},label)));
  head.append(header);
  rows.forEach(row=>{
    const line=el('tr');
    columns.forEach(([,format],i)=>{
      const cell=i===0?el('th',{scope:'row'},format(row)):el('td',{},format(row));
      line.append(cell);
    });
    body.append(line);
  });
  table.append(head,body);outer.append(table);
  return outer;
}

function analysisMetrics(rows){
  return analysisTable(rows,[
    ['工程',r=>analysisStages[r.stage]||r.stage],
    ['本人距離 ↓',r=>analysisNumber(r.own_chamfer)],
    ['別人−本人 ↑',r=>analysisNumber(r.margin_chamfer)],
    ['曲率誤差',r=>analysisNumber(r.estimated_turn_error??r.own_turn_error)],
    ['角度誤差',r=>analysisNumber(r.estimated_angle_error??r.own_angle_error)],
    ['縦横比誤差',r=>analysisNumber(r.own_aspect_error)],
    ['重心誤差',r=>analysisNumber(r.own_centroid_error)],
    ['内部余白誤差',r=>analysisNumber(r.own_whitespace_error)],
    ['筆画間隔誤差',r=>analysisNumber(r.estimated_stroke_gap_error??r.own_stroke_gap_error)],
    ['追加交差',r=>r.added_crossings??'—']
  ]);
}

function writerAnalysis(){
  const ticket=epoch;
  const message=el('p',{role:'status',class:'status'},'分析結果を読み込み中…');
  const container=el('div',{class:'analysis-root'});
  workspace.append(el('h2',{},'筆跡の工程分析'),message,container);
  api('/phase30/index.json').then(data=>{
    if(ticket!==epoch)return;
    status(message,`${data.canonical==='legacy'?'Phase 2.9の保存済みチェックポイント':'KanjiVG初期軌跡による再構成実験'} · 評価 ${data.counts.test} 領域 · 検証 ${data.counts.validation} 領域`);
    const writers=select({all:'すべて'});
    const chars=select({all:'すべて'});
    const components=select({all:'すべて'});
    const picks=select({});
    for(const [label,input] of [['筆記者',writers],['文字',chars],['部品',components],['評価領域',picks]]){
      input.setAttribute('aria-label',label);
    }
    const lookup=[...data.cases].sort((a,b)=>Number(a.fold!=='test')-Number(b.fold!=='test')||a.id-b.id);
    const values=(items,key)=>[...new Set(items.flatMap(r=>r[key]))].sort((a,b)=>a.localeCompare(b,'ja'));
    const options=(input,entries)=>input.replaceChildren(...entries.map(([v,name])=>el('option',{value:v},name)));
    options(writers,[['all','すべて'],...values(lookup,'writer').map(v=>[v,v])]);
    const filters=el('div',{class:'analysis-filters'});
    filters.append(field('筆記者',writers),field('文字',chars),field('部品',components),field('評価領域',picks));
    const details=el('div',{id:'analysis-case',class:'analysis-root','aria-live':'polite'});
    container.append(filters,details);

    function showCase(caseData){
      const nodeOptions=select({'':'字全体'});
      nodeOptions.setAttribute('aria-label','表示する構成要素');
      for(const n of caseData.nodes)nodeOptions.append(el('option',{value:n.key},`${n.element} ${n.role} · ${n.key}`));
      const comparison=el('div',{class:'analysis-tiles'});
      const metricContainer=el('div');
      const measurements=el('details');
      const measurementTable=el('div');
      measurements.append(el('summary',{},'各工程の特徴量'),measurementTable);
      const process=el('div');
      const info=el('p',{class:'analysis-sub'},
        `${caseData.character} · ${caseData.writer} · ${caseData.sample} · ${caseData.fold==='test'?'評価':'検証'} · ${caseData.character_status==='seen'?'母集団で既知':'母集団で未学習'}`);
      const readability=el('p',{class:'analysis-sub'},'可読性・自然さは人手評価待ちです。曲率、角度、筆画間隔は推定軌跡に対する差です。');
      details.replaceChildren(info,field('表示する構成要素',nodeOptions),comparison,process,metricContainer,measurements,readability);
      function renderNode(){
        const node=caseData.nodes.find(n=>n.key===nodeOptions.value);
        const chosen=caseData.parts[node?.key||'root'];
        const display=[
          analysisTile('原稿',el('img',{src:caseData.manuscript,alt:`${caseData.character}の手書き原稿`})),
          analysisTile('画像骨格',analysisSvg('画像骨格',[],{view:[0,0,109,109],skeleton:caseData.skeleton}))
        ];
        for(const [stage,paths] of Object.entries(caseData.stages)){
          const box=stage==='pre_repair'?chosen?.box:null;
          display.push(analysisTile(analysisStages[stage],analysisSvg(analysisStages[stage],paths,
            {view:[0,0,109,109],highlight:node?.strokes,box})));
        }
        comparison.replaceChildren(...display);
        process.replaceChildren();
        if(chosen?.donor){
          const images=el('div',{class:'analysis-tiles'});
          const donor=el('p',{class:'analysis-sub'},
            `参照例 ${chosen.character} · ${chosen.writer} · ${chosen.sample} · 同じ部品を含む本人の別文字 ${chosen.different_characters} 字`);
          const group=[['元の正規化部品',chosen.donor],['集約後',chosen.aggregated],['配置枠に拡縮',chosen.placed]];
          group.forEach(([name,paths],i)=>images.append(analysisTile(name,
            analysisSvg(name,paths,{box:i===2?chosen.box:null}))));
          process.append(donor,images);
        }else if(node){
          process.append(el('p',{class:'analysis-sub'},`直接参照した実例なし。経路 ${chosen?.route||'上位部品の形状に含まれる'}。`));
        }
        const rows=node?caseData.component_metrics.filter(r=>r.node===node.key):caseData.glyph_metrics;
        if(node && rows.length){
          const r=rows[0];
          process.prepend(el('p',{class:'analysis-sub'},
            `${r.population_known?'母集団で既知の部品':'母集団で未知の部品'} · 本人の別文字 ${r.support_distinct} 字 · 対照の別文字 ${r.rival_support_distinct} 字`));
        }
        metricContainer.replaceChildren(analysisMetrics(rows));
        measurementTable.replaceChildren(analysisTable(rows,[
          ['工程',r=>analysisStages[r.stage]||r.stage],
          ['接線の変化量',r=>analysisNumber(r.value_turn)],
          ['角度の主方向',r=>Math.hypot(r.value_angle_x,r.value_angle_y)>0.01
            ? analysisNumber(Math.atan2(r.value_angle_y,r.value_angle_x)*90/Math.PI)+'°' : '—'],
          ['縦横比（対数）',r=>analysisNumber(r.value_aspect)],
          ['重心 (x, y)',r=>`${analysisNumber(r.value_centroid_x)}, ${analysisNumber(r.value_centroid_y)}`],
          ['内部余白',r=>analysisNumber(r.value_whitespace)],
          ['筆画間隔',r=>analysisNumber(r.value_stroke_gap)]
        ]));
      }
      if(components.value!=='all'){
        const node=caseData.nodes.find(n=>n.element===components.value);
        if(node)nodeOptions.value=node.key;
      }
      nodeOptions.onchange=renderNode;
      renderNode();
    }

    let revision=0;
    async function loadCase(){
      const run=++revision;
      if(picks.value===''){
        details.setAttribute('aria-busy','false');
        details.replaceChildren(el('p',{},'該当する評価領域がありません。'));
        return;
      }
      details.setAttribute('aria-busy','true');
      try{
        const result=await api(`/phase30/cases/${picks.value}.json`);
        if(ticket===epoch && run===revision)showCase(result);
      }catch(e){
        if(ticket===epoch && run===revision)details.replaceChildren(el('p',{class:'error'},e.message));
      }finally{
        if(ticket===epoch && run===revision)details.setAttribute('aria-busy','false');
      }
    }
    function updateFilters(change){
      const people=lookup.filter(r=>writers.value==='all'||r.writer===writers.value);
      if(change==='writer')options(chars,[['all','すべて'],...values(people,'character').map(v=>[v,v])]);
      const letters=people.filter(r=>chars.value==='all'||r.character===chars.value);
      if(change!=='component')options(components,[['all','すべて'],...values(letters,'elements').map(v=>[v,v])]);
      const selected=letters.filter(r=>components.value==='all'||r.elements.includes(components.value));
      options(picks,selected.map(r=>[String(r.id),`${r.character} · ${r.sample}`]));
      loadCase();
    }
    writers.onchange=()=>updateFilters('writer');
    chars.onchange=()=>updateFilters('character');
    components.onchange=()=>updateFilters('component');
    picks.onchange=loadCase;
    updateFilters('writer');

    const budget=el('details');
    const sampleCount = r => r.budget==='full' ? Infinity : Number(r.budget);
    const budgetRows = [...data.budget_summary].sort((a,b)=>
      a.schedule.localeCompare(b.schedule) || a.stage.localeCompare(b.stage) ||
      (a.budget===b.budget ? 0 : sampleCount(a)-sampleCount(b)));
    budget.append(el('summary',{},'筆記者ごとの学習量を比較'),analysisTable(budgetRows,[
      ['学習順序',r=>r.schedule==='diverse_first'?'異なる文字から':'反復の多い文字から'],
      ['原稿数',r=>r.budget==='full'?'全件':r.budget],
      ['方式',r=>analysisStages[r.stage]],
      ['異なる字数',r=>analysisNumber(r.distinct_characters)],
      ['本人距離 ↓',r=>analysisNumber(r.own_chamfer)],
      ['別人−本人 ↑',r=>analysisNumber(r.margin_chamfer)],
      ['本人を識別',r=>`${Math.round(r.paired_win*100)}%`]
    ]));
    container.append(budget);
    for(const p of data.paragraph_examples){
      const gallery=el('div',{class:'analysis-tiles'});
      gallery.append(analysisTile('原稿',el('img',{src:p.manuscript,alt:p.text})));
      for(const [stage,paths] of Object.entries(p.stages)){
        gallery.append(analysisTile(analysisStages[stage],analysisSvg(analysisStages[stage],paths)));
      }
      container.append(panel(`${p.direction==='vertical'?'縦書き':'横書き'}の比較 · ${p.text}`,gallery));
    }
    const downloads=el('div',{class:'analysis-downloads'});
    for(const [file,label] of [
      ['writer-stages','筆記者別集計 CSV'],['character-stages','文字別集計 CSV'],
      ['component-stages','部品別集計 CSV']
    ])downloads.append(el('a',{href:`/phase30/tables/${file}.csv`,download:`${file}.csv`},label));
    container.append(downloads,el('p',{class:'analysis-sub'},data.corpus));
  }).catch(e=>{if(ticket===epoch)status(message,e.message,true);});
}
