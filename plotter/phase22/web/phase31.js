'use strict';

const auditStages = [
  ['original','元原稿の切り出し枠'], ['corrected','補正画像の文字領域'],
  ['threshold','二値化'], ['clean','微小成分を除去'],
  ['normalized','正規化したインク'], ['normalized_skeleton','正規化後の画像骨格'],
  ['normalized_reference','KanjiVGの筆記枠'], ['reference','KanjiVGを原稿枠に表示'],
  ['affine','全体の位置合わせ'], ['matched','骨格点との対応'],
  ['centerline','推定した連続軌跡'], ['bezier','Bézier制御点'],
  ['refit_candidate','原稿に再適合した候補'], ['A','A 最終教師'],
  ['inverse_mask','正規化を戻したインク'], ['inverse','教師を元画像へ逆変換'],
  ['difference_A','A 原稿との差'], ['skeleton','原寸の細線化（B・C）'],
  ['branches','骨格の枝と分岐（B・C）'],
  ['ocr_label_only','OCR文字だけに差し替え'], ['ocr_box_only','OCRの切り出し枠だけに差し替え']
];
const auditStageLabels = {
  ...Object.fromEntries(auditStages),
  paper_ink:'元原稿のインク', denoise:'微小成分を除去', native_skeleton:'原寸の画像骨格'
};
const auditMethods = {
  A:'A 現行の教師ストローク', B:'B 骨格を直接ベクトル化',
  C:'C 骨格にKanjiVGの筆画IDを対応', D:'D 人手で描く参照線'
};
const auditColors=['#05746e','#c0322e','#435eb6','#934488','#986416','#2c739c'];
const auditNum=(x,places=3)=>Number.isFinite(x)?x.toFixed(places):'—';
const auditChoice=(label,values)=>{
  const input=select(values);
  input.setAttribute('aria-label',label);
  return input;
};

function auditTile(label,content,metric){
  const figure=el('figure',{class:'audit-tile'});
  figure.append(el('figcaption',{},label),content);
  if(metric)figure.append(el('small',{},metric));
  return figure;
}

function auditSvg(row,stage,options){
  const original=stage==='original'||stage==='inverse';
  const normalized=stage.startsWith('normalized');
  const [width,height]=original
    ? [row.original_box[2]-row.original_box[0],row.original_box[3]-row.original_box[1]]
    : normalized?[109,109]:row.size;
  const graphic=sv('svg',{viewBox:`0 0 ${width} ${height}`,role:'img',
    'aria-label':auditMethods[stage]||auditStageLabels[stage]||stage});
  const size=Math.max(width,height), dot=size*.016, lineWidth=size*.015;
  const pathLine=(p,color,extra={})=>sv('polyline',{
    points:p.map(x=>x.join(',')).join(' '),fill:'none',stroke:color,
    'stroke-width':lineWidth,'stroke-linecap':'round','stroke-linejoin':'round',...extra
  });
  const marker=(p,color,r=dot)=>sv('circle',{cx:p[0],cy:p[1],r,fill:color});
  const background=stage==='normalized_reference'?'normalized':original?'original':
    row.layers[stage]?stage:'raw_aligned';
  if(options.ink && row.layers[background]){
    graphic.append(sv('image',{href:row.layers[background],width,height}));
  }
  if(normalized && row.normalization){
    const [x,y]=row.normalization.left.map(x=>x*109/144);
    const [w,h]=row.normalization.extent.map(x=>x*109/144);
    graphic.append(sv('rect',{x,y,width:w,height:h,fill:'none',stroke:'#007a74','stroke-width':.55}));
  }
  if(original){
    const rawPoly=row.original_polygon.map(p=>[p[0]-row.original_box[0],p[1]-row.original_box[1]]);
    graphic.append(pathLine([...rawPoly,rawPoly[0]],'#008395',{'stroke-dasharray':`${dot*2} ${dot*1.5}`}));
  }
  if(!options.paths)return graphic;
  const group=sv('g',{opacity:options.alpha});
  graphic.append(group);
  const shapes=row.stages[stage]||row.methods[stage]||{};
  let paths=shapes.lines||[];
  let ids=shapes.ids||[];
  if(stage==='inverse'){paths=row.methods.A.original_lines;ids=row.methods.A.ids;}
  if(stage==='normalized_reference'){
    (row.cell_reference||[]).forEach((curve,i)=>{
      group.append(sv('path',{d:path(curve),fill:'none',stroke:auditColors[i%auditColors.length],
        'stroke-width':lineWidth,'stroke-linecap':'round'}));
    });
  }
  if(stage==='branches'){
    paths=row.branches.map(x=>x.points);
    ids=row.branches.map(x=>x.id);
    if(options.branches){
      for(const p of row.vertices.junctions)group.append(marker(p,'#c0322e',dot*1.4));
      for(const p of row.vertices.isolated)group.append(marker(p,'#915415',dot*1.45));
    }
  }
  if(stage==='matched'){
    for(const match of (row.matches||[])){
      for(let i=0;i<match.from.length;i+=3){
        group.append(pathLine([match.from[i],match.to[i]],'#ac6122',{'stroke-width':lineWidth*.55}));
        group.append(marker(match.to[i],'#b0432f',dot*.65));
      }
    }
  }
  if(options.controls && shapes.cubics){
    for(const curve of shapes.cubics)for(const c of curve){
      group.append(pathLine(c,'#8a9cac',{'stroke-width':lineWidth*.55}));
      for(const p of c.slice(1,3))group.append(marker(p,'#486a8d',dot*.7));
    }
  }
  for(let i=0;i<paths.length;i++){
    const p=paths[i], number=ids[i]||i+1, color=auditColors[(number-1)%auditColors.length];
    if(!p.length)continue;
    group.append(pathLine(p,color));
    if(options.ends){
      group.append(marker(p[0],color));
      group.append(sv('rect',{x:p.at(-1)[0]-dot*.7,y:p.at(-1)[1]-dot*.7,width:dot*1.4,
        height:dot*1.4,fill:'none',stroke:color,'stroke-width':lineWidth*.7}));
    }
    if(stage==='branches' && options.branches){
      const q=p[Math.floor((p.length-1)/2)];
      const t=sv('text',{x:q[0]+dot,y:q[1]-dot,'font-size':Math.max(size*.054,2),fill:color,
        stroke:'#fff','stroke-width':lineWidth*.7,'paint-order':'stroke'});
      t.textContent=number;group.append(t);
    }
  }
  if(options.branches){
    for(const hit of shapes.crossings||[])group.append(marker(hit.point,'#c0322e',dot*1.3));
  }
  return graphic;
}

function auditTable(headers, rows){
  const wrapper=el('div',{class:'analysis-scroll'});
  const table=el('table'),thead=el('thead'),tr=el('tr'),tbody=el('tbody');
  headers.forEach(label=>tr.append(el('th',{scope:'col'},label)));
  thead.append(tr);
  for(const row of rows){
    let line=el('tr');
    row.forEach((value,i)=>line.append(el(i?'td':'th',i?{}:{scope:'row'},String(value??'—'))));
    tbody.append(line);
  }
  table.append(thead,tbody);wrapper.append(table);return wrapper;
}

function auditJsonDownload(name,data){
  const url=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}));
  const link=el('a',{href:url,download:name});
  link.click();
  setTimeout(()=>URL.revokeObjectURL(url),1000);
}

function strokeAudit(){
  const ticket=epoch;
  const main=el('div',{class:'analysis-root'});
  const message=el('p',{role:'status',class:'status'},'監査結果を読み込み中…');
  workspace.append(el('h2',{},'ストローク抽出監査'),message,main);
  if(info.nativeAudit)main.before(button('原寸骨格の復元を比較',{},()=>route('native-audit')));
  if(info.recognitionAudit)main.before(button('認識・文字領域の比較',{},()=>route('recognition-audit')));

  api('/phase31/index.json').then(index=>{
    if(ticket!==epoch)return;
    status(message,`${index.pages.length}原稿 · ${index.cases.length}領域 · Aの原稿インクIoUが低い順`);
    const writers=auditChoice('筆記者',{all:'すべて'});
    const chars=auditChoice('文字',{all:'すべて'});
    const pages=auditChoice('原稿',{all:'すべて'});
    const picks=auditChoice('監査する文字領域',{});
    const filters=el('div',{class:'analysis-filters'});
    filters.append(field('筆記者',writers),field('原稿',pages),field('文字',chars),field('監査する文字領域',picks));
    const content=el('div',{class:'analysis-root',id:'phase31-case'});
    const rank=el('div',{class:'audit-rank'});
    const ranking=el('details',{open:''});
    ranking.append(el('summary',{},'失敗例ランキング'),rank);
    main.append(filters,ranking,content);
    const options=(input,values,all=true)=>input.replaceChildren(
      ...(all?[el('option',{value:'all'},'すべて')]:[]),
      ...values.map(([value,label])=>el('option',{value},label))
    );
    const distinct=(items,key)=>[...new Set(items.map(r=>r[key]))].sort((a,b)=>a.localeCompare(b,'ja')).map(v=>[v,v]);
    options(writers,distinct(index.cases,'writer'));
    let request=0;
    let view={alpha:.86,ink:true,paths:true,ends:true,controls:false,branches:true,zoom:1};

    async function load(){
      const turn=++request;
      if(!picks.value){
        content.setAttribute('aria-busy','false');
        content.replaceChildren(el('p',{},'該当する領域がありません。'));return;
      }
      content.setAttribute('aria-busy','true');
      try{
        const record=await api('/phase31/cases/'+picks.value);
        if(ticket!==epoch||turn!==request)return;
        show(record);
      }catch(e){if(ticket===epoch&&turn===request)content.replaceChildren(el('p',{class:'error'},e.message));}
      finally{if(ticket===epoch&&turn===request)content.setAttribute('aria-busy','false');}
    }

    function filtersChanged(change){
      const w=index.cases.filter(r=>writers.value==='all'||r.writer===writers.value);
      if(change==='writer')options(pages,distinct(w,'page'));
      const p=w.filter(r=>pages.value==='all'||r.page===pages.value);
      if(change!=='char')options(chars,distinct(p,'character'));
      const rows=p.filter(r=>chars.value==='all'||r.character===chars.value);
      options(picks,rows.map(r=>[r.id,`${r.character} · ${r.sample} · IoU ${auditNum(r.a_iou)}`]),false);
      rank.replaceChildren(...rows.slice(0,10).map((r,i)=>button(
        `${i+1}. ${r.character} · ${r.id} · ${auditNum(r.a_iou)}`,
        {'aria-label':`失敗例 ${r.id}`},()=>{picks.value=r.id;load();}
      )));
      load();
    }
    writers.onchange=()=>filtersChanged('writer');
    pages.onchange=()=>filtersChanged('page');
    chars.onchange=()=>filtersChanged('char');
    picks.onchange=load;

    function show(record){
      const row=record.case;
      const toolbar=el('div',{class:'audit-toolbar'});
      const stageStrip=el('div',{class:'audit-strip','aria-label':'抽出工程'});
      const comparison=el('div',{class:'audit-strip','aria-label':'方式A〜Dの比較'});
      const notice=el('p',{class:'analysis-sub'});
      const frame=row.normalization;
      const state=record.revision?`修正リビジョン ${record.revision}`:'固定監査結果';
      const ocr=row.ocr;
      const headline=el('h3',{},`${row.character} · ${row.writer} · ${row.sample}`);
      notice.textContent=`${state} · 公開ラベル ${row.published_character} · OCR ${ocr?.detected??'—'} · 文字枠IoU ${auditNum(ocr?.box_iou)} · 傾き補正 ${auditNum(row.page_correction_deg,1)}°`;
      const pageDetails=el('details');
      const pageStrip=el('div',{class:'audit-strip'});
      for(const [asset,label] of [['original','元のページ'],['resized','縮小・グレー化'],['illumination','背景補正'],['corrected','傾き補正後'],['regions','公開文・OCRの行と文字枠']]){
        const url=`/phase31/pages/${row.page}/${asset}.png`;
        const link=el('a',{href:url,target:'_blank',rel:'noopener'});
        link.append(el('img',{src:url,alt:label,loading:'lazy'}));
        pageStrip.append(auditTile(label,link));
      }
      pageDetails.append(el('summary',{},'原稿・ページ補正・OCR配置'),pageStrip,
        el('a',{href:`/phase31/pages/${row.page}/inspection.json`,target:'_blank',rel:'noopener'},'検出行・認識文字・領域座標'));
      if(ocr)api(`/phase31/pages/${row.page}/inspection.json`).then(p=>{
        if(pageDetails.isConnected){
          pageDetails.append(el('p',{class:'analysis-sub'},`公開行 ${p.published_lines[row.line]?.text??'—'}`),
            el('p',{class:'analysis-sub'},`OCR行 ${p.ocr.lines[ocr.ocr_line]?.text??'—'}`));
        }
      }).catch(()=>{});

      const shownFields=[
        ['ink','原稿'],['paths','軌跡'],['ends','始点・終点'],['controls','Bézier制御点'],['branches','交差・分岐・枝番号']
      ];
      for(const [key,label] of shownFields){
        const input=el('input',{type:'checkbox'});input.checked=view[key];
        input.onchange=()=>{view[key]=input.checked;render();};
        const wrap=el('label');wrap.append(input,document.createTextNode(label));toolbar.append(wrap);
      }
      for(const [key,label,min,max,step] of [['alpha','軌跡の透明度',0,1,.05],['zoom','拡大倍率',.65,3,.05]]){
        const input=el('input',{type:'range',min,max,step,value:view[key],'aria-label':label});
        input.oninput=()=>{view[key]=Number(input.value);render();};
        toolbar.append(field(label,input));
      }
      function render(){
        for(const strip of [stageStrip,comparison])strip.style.setProperty('--audit-zoom',view.zoom);
        const metaFor=s=>s?.ink_iou!=null?`インクIoU ${auditNum(s.ink_iou)}`:null;
        stageStrip.replaceChildren(...auditStages.filter(([name])=>!name.startsWith('ocr_')||row.stages[name]).map(([name,label])=>
          auditTile(label,auditSvg(row,name,view),metaFor(name==='A'?row.methods.A.scores:row.stage_metrics[name]))
        ));
        comparison.replaceChildren(...Object.entries(auditMethods).map(([key,label])=>{
          const m=row.methods[key];
          const note=key==='D'&&m.review==='unreviewed'?'人手確認・描画なし':
            key==='D'&&m.review==='draft'?'下書き':metaFor(m.scores);
          return auditTile(label,auditSvg(row,key,view),note);
        }));
      }
      render();
      const tables=el('details');
      const stageTable=auditTable(['工程','原稿インクIoU','消失','余分','画像骨格距離','縦横比（対数）','形状主軸°'],
        Object.entries(row.stage_metrics).map(([name,x])=>[
          auditStageLabels[name]||name, auditNum(x.ink_iou),
          auditNum(x.ink_missing),auditNum(x.ink_extra),auditNum(x.skeleton_chamfer_100),
          auditNum(x.log_aspect),auditNum(x.axis_deg,1)
        ]));
      const methodTable=auditTable(['方式','軌跡本数','原稿インクIoU','骨格距離','原稿インク外の点'],
        Object.entries(row.methods).map(([name,x])=>[
          name,x.ids.length,auditNum(x.scores?.ink_iou),auditNum(x.scores?.skeleton_chamfer_100),auditNum(x.scores?.outside_raw)
        ]));
      tables.append(el('summary',{},'工程・方式別の誤差'),stageTable,methodTable);
      const frameNote=el('p',{class:'analysis-sub'},
        frame?`補正座標の枠 [${row.box.join(', ')}] px · 正規化倍率 ${frame.px_per_cell.map(x=>auditNum(x)).join(' × ')} px/単位 · 位置合わせの拡縮 ${frame.registration_scale.map(x=>auditNum(x)).join(' × ')} · 正規化の逆変換IoU ${auditNum(frame.ink_roundtrip.iou)}`:(row.a_error||'正規化の記録なし'));
      const review=auditEditor(record,show);
      const exports=el('div',{class:'analysis-downloads'});
      exports.append(
        el('a',{href:'/phase31/images/'+row.id,download:`${row.id}-stages.png`},'比較画像 PNG'),
        button('座標 JSON',{},()=>auditJsonDownload(`${row.id}-coordinates.json`,{
          sample:row.sample,source_sha256:row.source_sha256,box:row.box,original_box:row.original_box,
          original_polygon:row.original_polygon,working_from_original:row.working_from_original,
          normalization:row.normalization,methods:row.methods,stages:row.stages,branches:row.branches,matches:row.matches
        })),
        button('評価 JSON',{},()=>auditJsonDownload(`${row.id}-evaluation.json`,{
          sample:row.sample,ocr:row.ocr,stages:row.stage_metrics,strokes:row.stroke_metrics,
          methods:Object.fromEntries(Object.entries(row.methods).map(([k,v])=>[k,v.scores]))
        }))
      );
      for(const [name,label] of [['stages','工程CSV'],['strokes','筆画CSV'],['methods','方式CSV'],['ocr-alignment','OCR照合CSV']]){
        exports.append(el('a',{href:`/phase31/tables/${name}.csv`,download:`${name}.csv`},label));
      }
      content.replaceChildren(headline,notice,pageDetails,toolbar,stageStrip,
        el('h3',{},'同じ原稿で方式A〜Dを比較'),comparison,frameNote,tables,review,exports);
    }

    function auditEditor(record,refresh){
      const row=record.case;
      const edit=structuredClone(record.edits);
      const details=el('details',{class:'audit-review'});
      const result=el('p',{role:'status',class:'status'});
      const character=el('input',{type:'text',value:edit.character,'aria-label':'修正する文字ラベル'});
      const inputs=edit.box.map((x,i)=>el('input',{type:'number',value:x,'aria-label':['左 x','上 y','右 x','下 y'][i]}));
      const boxRow=el('div',{class:'analysis-filters'});
      boxRow.append(field('文字ラベル',character),...inputs.map((input,i)=>field(['左 x','上 y','右 x','下 y'][i],input)));
      const stroke=auditChoice('KanjiVGの筆画',Object.fromEntries(row.reference_ids.map((id,i)=>[i+1,`${i+1}画 · ${row.reference_types[i]||id}`])));
      const route=el('input',{type:'text',placeholder:'例 2, -5, 8','aria-label':'順に通る骨格の枝'});
      const checked=el('input',{type:'checkbox','aria-label':'人手で確認済み'});
      checked.checked=edit.confirmed;
      stroke.onchange=()=>{
        const chosen=edit.matches[stroke.value];
        route.value=chosen ? (chosen.length ? chosen.join(', ') : 'なし') : '';
      };
      stroke.onchange();
      function applyRoute(){
        if(route.value.trim()==='なし'){
          edit.matches[stroke.value]=[];
          return;
        }
        const tokens=route.value.trim().split(/[ ,、]+/).filter(Boolean);
        if(tokens.some(x=>!(/^-?[1-9][0-9]*$/.test(x))))throw Error('符号つき整数の枝番号を入力してください');
        if(tokens.length)edit.matches[stroke.value]=tokens.map(Number);
        else delete edit.matches[stroke.value];
      }
      const desk=el('div',{class:'audit-draw'});
      const drawing=auditSvg(row,'raw_aligned',{ink:true,paths:false});
      const penLayer=sv('g');drawing.append(penLayer);desk.append(drawing);
      let active=null;
      function draw(){
        penLayer.replaceChildren();
        for(const p of [...edit.strokes,...(active?[active]:[])]){
          penLayer.append(sv('polyline',{points:p.map(q=>q.join(',')).join(' '),fill:'none',
            stroke:'#0a7e75','stroke-width':Math.max(...row.size)*.018,'stroke-linecap':'round','stroke-linejoin':'round'}));
        }
      }
      function xy(event){
        const p=new DOMPoint(event.clientX,event.clientY).matrixTransform(drawing.getScreenCTM().inverse());
        return [p.x,p.y].map((x,i)=>Math.round(Math.max(0,Math.min(row.size[i],x))*100)/100);
      }
      drawing.onpointerdown=e=>{
        if(edit.strokes.length>=80)return;
        drawing.setPointerCapture(e.pointerId);active=[xy(e)];checked.checked=false;draw();
      };
      drawing.onpointermove=e=>{
        if(!active||active.length>=160)return;
        const p=xy(e), q=active.at(-1);
        if(Math.hypot(p[0]-q[0],p[1]-q[1])<Math.max(...row.size)/140)return;
        active.push(p);draw();
      };
      drawing.onpointerup=()=>{
        if(active?.length>=2)edit.strokes.push(active);
        active=null;draw();
      };
      drawing.onpointercancel=()=>{active=null;draw();};
      draw();
      async function save(boxOnly){
        if(result.dataset.busy==='true')return;
        result.dataset.busy='true';
        try{
          if(!boxOnly)applyRoute();
          const patch=boxOnly
           ? {character:character.value.trim(),box:inputs.map(x=>Number(x.value)),confirmed:false,matches:{},strokes:[]}
           : {...edit,confirmed:checked.checked};
          const payload=await api('/api/phase31/review',{id:row.id,revision:record.revision,...patch});
          if(details.isConnected){refresh(payload);content.querySelector('.audit-review').open=true;}
        }catch(e){status(result,e.message,true);}
        finally{result.dataset.busy='false';}
      }
      const buttons=el('div',{class:'analysis-downloads'});
      buttons.append(button('枠・ラベルを保存',{},()=>save(true)),
        button('枝の指定を追加',{},()=>{try{applyRoute();status(result,'枝の指定を下書きに追加しました');}catch(e){status(result,e.message,true);}}),
        button('最後の参照線を取り消す',{},()=>{edit.strokes.pop();checked.checked=false;draw();}),
        button('対応・参照ストロークを保存',{},()=>save(false)));
      const confirmation=el('label');confirmation.append(checked,document.createTextNode('参照線を人手で確認済み'));
      details.append(el('summary',{},'OCRラベル・切り出し・筆画対応を修正'),boxRow,
        el('p',{class:'analysis-sub'},'枠・ラベルを変更すると対応と参照線を描き直します。負の枝番号は逆向き、「なし」は未対応です。'),
        field('KanjiVGの筆画',stroke),field('順に通る骨格の枝',route),
        el('p',{class:'analysis-sub'},'Dの筆画は原稿の上をドラッグして描きます。'),desk,confirmation,buttons,result);
      return details;
    }

    filtersChanged('writer');
  }).catch(e=>{if(ticket===epoch)status(message,e.message,true);});
}
