'use strict';

function nativeAudit(){
  const active=epoch;
  const title=el('h2',{},'原寸骨格のストローク復元');
  const statusLine=el('p',{role:'status',class:'status'},'評価結果を読み込んでいます…');
  const content=el('div',{class:'analysis-root'});
  const bar=el('div',{class:'analysis-filters'});
  const writer=auditChoice('筆記者',{all:'すべて'});
  const subset=auditChoice('領域',{all:'すべて',high:'高信頼候補',prior:'以前の切り出し除外',mismatch:'転記と認識が不一致'});
  const order=auditChoice('並び順',{failure:'D のインクIoUが低い順',gap:'D が A より悪化した順',gain:'D が A より改善した順'});
  const samples=auditChoice('復元対象',{});
  bar.append(field('筆記者',writer),field('領域',subset),field('並び順',order),field('復元対象',samples));
  workspace.append(title,button('ストローク抽出監査に戻る',{},()=>route('stroke-audit')),statusLine,bar,content);

  api('/phase33/index.json').then(index=>{
    if(active!==epoch)return;
    status(statusLine,`${index.n}領域 · 高信頼候補 ${index.high}領域（自動選定）`);
    for(const id of [...new Set(index.cases.map(c=>c.writer))].sort()){
      writer.append(el('option',{value:id},id));
    }
    let request=0;
    function select(){
      const rows=index.cases.filter(c=>(writer.value==='all'||c.writer===writer.value)&&(
        subset.value==='all'||(subset.value==='high'&&c.high)||(subset.value==='prior'&&c.prior_crop_rejection)||
        (subset.value==='mismatch'&&c.label_disagreement)
      ));
      const gap=c=>c.a===null?null:c.d-c.a;
      rows.sort((a,b)=>order.value==='failure'?a.d-b.d:order.value==='gain'?(gap(b)??-2)-(gap(a)??-2):(gap(a)??2)-(gap(b)??2));
      samples.replaceChildren(...rows.map(r=>el('option',{value:r.id},`${r.character} · ${r.id} · D ${r.d.toFixed(3)}`)));
      load();
    }
    async function load(){
      const serial=++request;
      if(!samples.value){
        content.replaceChildren(el('p',{},'該当する領域がありません。'));
        return;
      }
      try{
        const data=await api('/phase33/cases/'+samples.value);
        if(active===epoch&&serial===request)show(data);
      }catch(error){
        if(active===epoch&&serial===request)content.replaceChildren(el('p',{class:'error'},error.message));
      }
    }
    function show(row){
      const [w,h]=row.size;
      const pick=auditChoice('復元方式',{B:'B 直接',C:'C 短枝処理',D:'D 画像から連結',E:'E 構造情報を補助'});
      pick.value='D';
      const display=auditChoice('比較レイヤー',{curve:'現行 A と復元曲線',paths:'連結経路',diff:'インクの過不足'});
      const opacity=el('input',{type:'range',min:0,max:1,step:.05,value:.9,'aria-label':'軌跡の透明度'});
      const controls=el('div',{class:'audit-toolbar'});
      controls.append(field('復元方式',pick),field('比較レイヤー',display),field('軌跡の透明度',opacity));
      const comparison=el('div',{class:'recognition-comparison'});
      const stages=el('div',{class:'audit-strip'});
      function canvas(name, image=row.layers.aligned){
        const svg=sv('svg',{viewBox:`0 0 ${w} ${h}`,role:'img','aria-label':name});
        const tile=sv('image',{href:image,x:0,y:0,width:w,height:h});
        svg.append(tile);
        return svg;
      }
      function lines(svg,paths,color){
        for(const path of paths){
          if(path.length===1){
            svg.append(sv('circle',{cx:path[0][0],cy:path[0][1],r:Math.max(w,h)*.009,fill:color,opacity:opacity.value}));
          }else{
            svg.append(sv('polyline',{points:path.map(p=>p.join(',')).join(' '),fill:'none',stroke:color,
              'stroke-width':Math.max(w,h)*.014,opacity:opacity.value,'stroke-linecap':'round'}));
          }
        }
      }
      function render(){
        const method=row.methods[pick.value];
        const original=el('img',{src:row.layers.native,alt:'原寸の元原稿',class:'recognition-original'});
        const overlay=canvas('現行方式と原寸方式の重ね合わせ',display.value==='diff'?method.difference:row.layers.aligned);
        if(display.value==='curve'){
          if(row.methods.A)lines(overlay,row.methods.A.lines,'#4f51bb');
          lines(overlay,method.lines,'#b73049');
        }
        if(display.value==='paths'){
          method.routes.forEach((route,i)=>lines(overlay,route.map(id=>row.branches[Math.abs(id)-1]),
            ['#b73049','#147c67','#b76c13','#545ac3'][i%4]));
          lines(overlay,method.junction_decisions.filter(j=>j.status==='ambiguous').map(j=>[j.point]),'#1a1a1a');
        }
        const descriptions={curve:'青紫 A・赤 復元曲線',paths:'経路ごとに色分け · 黒は連結保留',diff:'青 未被覆インク・赤 余分な線'};
        comparison.replaceChildren(original,auditTile(descriptions[display.value],overlay));
        const panels=[
          ['原寸骨格・分岐点',row.branches,row.junctions],
          ['正規化後に得た骨格',row.normalized_skeleton.map(p=>[p]),[]],
          ['除去した枝',row.removed.map(i=>row.branches[i-1]),[]],
        ];
        stages.replaceChildren(...panels.map(([label,paths,junctions])=>{
          const panel=canvas(label);
          lines(panel,paths,'#147b69');
          lines(panel,junctions.map(p=>[p]),'#cc374a');
          return auditTile(label,panel);
        }));
      }
      pick.onchange=display.onchange=opacity.oninput=render;
      const table=auditTable(['工程・方式','インクIoU','未被覆','インク外','端点距離 px','閉路増減','経路数'],
        [...Object.entries(row.stages),...Object.entries(row.methods).map(([m,v])=>[m,v.scores])]
          .map(([m,v])=>[m,...['ink_iou','ink_missing','outside_raw','endpoint_chamfer_px','delta_cycles','paths']
          .map(k=>Number.isFinite(v[k])?v[k].toFixed(3):'—')]));
      render();
      content.replaceChildren(el('p',{class:'analysis-sub'},
        `${row.writer} · ${row.id} · OCR「${row.character}」 · 公開転記「${row.expected??'—'}」 · ${row.high?'高信頼候補':'全領域評価'}`),
        controls,comparison,stages,el('h3',{},'工程別・方式別の評価'),table);
    }
    writer.onchange=subset.onchange=order.onchange=select;
    samples.onchange=load;
    const downloads=el('div',{class:'analysis-downloads'});
    for(const name of ['summary','regions','stages','characters','writers','writer-variation']){
      downloads.append(el('a',{href:`/phase33/tables/${name}.csv`,download:`${name}.csv`},`${name} CSV`));
    }
    workspace.append(downloads);
    select();
  }).catch(error=>{if(active===epoch)status(statusLine,error.message,true);});
}
