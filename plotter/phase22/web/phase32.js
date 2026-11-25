'use strict';

const recognitionNames={
  A:'A 既存OCR',B:'B ver.2',C:'C 文脈',D:'D 領域探索',
  E:'E 文脈と領域探索',F:'F 既知転記',G:'G 人手確認'
};
const recognitionColors={A:'#4754a4',B:'#008276',C:'#3c6cab',D:'#a75e1e',E:'#b33650',F:'#8156ae',G:'#146635'};
const recognitionStatus={aligned:'画像と転記が一致',image_candidate:'画像候補あり・確認待ち',conflict:'画像と転記が不一致',
  missing_region:'対応する領域なし',extra_region:'余分な領域',confirmed:'人手確認済み',unreviewed:'未確認',draft:'下書き'};
const recNumber=x=>Number.isFinite(x)?x.toFixed(3):'—';

function recognitionAudit(){
  const ticket=epoch;
  const notice=el('p',{role:'status',class:'status'},'評価結果を読み込んでいます…');
  const root=el('div',{class:'analysis-root'});
  const top=el('div',{class:'recognition-title'});
  top.append(el('h2',{},'手書き認識・文字領域の監査'),
    button('ストローク抽出監査に戻る',{},()=>route('stroke-audit')));
  workspace.append(top,notice,root);
  api('/phase32/index.json').then(index=>{
    if(ticket!==epoch)return;
    status(notice,`${index.pages.length}原稿 · 未知文A〜Eと既知転記Fを比較 · 人手確認 ${index.human_reviewed}件（評価時点）`);
    const writer=auditChoice('筆記者',{all:'すべて'});
    const page=auditChoice('原稿',{all:'すべて'});
    const category=auditChoice('確認対象',{all:'すべて',label:'認識不一致',crop:'領域が変更された例',
      rejected:'以前の切り出し除外',low:'低信頼度',changes:'文字補正があった例'});
    const sample=auditChoice('評価領域',{});
    const filters=el('div',{class:'analysis-filters'});
    filters.append(field('筆記者',writer),field('原稿',page),field('確認対象',category),field('評価領域',sample));
    const content=el('div',{class:'analysis-root',id:'phase32-case'});
    root.append(filters,content);
    const listing=(input,values,all=true)=>input.replaceChildren(
      ...(all?[el('option',{value:'all'},'すべて')]:[]),
      ...values.map(([v,label])=>el('option',{value:v},label)));
    const values=(rows,key)=>[...new Set(rows.map(r=>r[key]))].sort().map(v=>[v,v]);
    listing(writer,values(index.cases,'writer'));
    let request=0;
    let method='E';
    let alpha=.88;
    let showRegions=false;
    function filter(resetPages=false){
      const people=index.cases.filter(r=>writer.value==='all'||r.writer===writer.value);
      if(resetPages)listing(page,values(people,'page'));
      const rows=people.filter(r=>
        (page.value==='all'||r.page===page.value)&&(
          category.value==='all'||
          (category.value==='label'&&r.expected!==r.combined)||
          (category.value==='crop'&&r.cut_changed)||
          (category.value==='rejected'&&r.prior_crop_rejection)||
          (category.value==='changes'&&r.changed)||
          (category.value==='low'&&r.quality<index.thresholds.E)
        ));
      listing(sample,rows.map(r=>[r.id,`${r.expected??'挿入'}（B ${r.ocr??'欠落'} / E ${r.combined??'欠落'}） · ${r.id}`]),false);
      load();
    }
    async function load(){
      const serial=++request;
      if(!sample.value){
        content.replaceChildren(el('p',{},'該当する領域がありません。'));
        return;
      }
      try{
        const record=await api('/phase32/cases/'+sample.value);
        if(ticket===epoch&&serial===request)show(record);
      }catch(e){if(ticket===epoch&&serial===request)content.replaceChildren(el('p',{class:'error'},e.message));}
    }
    writer.onchange=()=>filter(true);
    page.onchange=()=>filter();
    category.onchange=()=>filter();
    sample.onchange=load;

    function show(record){
      const row=record.case, [w,h]=row.page_size;
      const url=`/phase31/pages/${row.page}/corrected.png`;
      const chooser=auditChoice('比較する方式',recognitionNames);
      chooser.value=method;
      const opacity=el('input',{type:'range',min:0,max:1,step:.05,value:alpha,'aria-label':'教師ストロークの透明度'});
      const regions=el('input',{type:'checkbox','aria-label':'ページ上の文字枠を表示'});
      regions.checked=showRegions;
      const large=el('div',{class:'recognition-comparison'});
      const strips=el('div',{class:'audit-strip'});
      const overlay=el('div',{class:'audit-strip'});
      const stats=el('div',{class:'analysis-root'});
      const frame=el('p',{class:'analysis-sub'});
      const current=el('p',{class:'analysis-sub'});
      const review=el('details',{class:'audit-review'});
      function painter(box,label){
        const graphic=sv('svg',{viewBox:(box||[0,0,w,h]).join(' '),role:'img','aria-label':label});
        graphic.append(sv('image',{href:url,x:0,y:0,width:w,height:h}));
        return graphic;
      }
      function outline(box,color,width){
        return sv('rect',{x:box[0],y:box[1],width:box[2]-box[0],height:box[3]-box[1],
          fill:'none',stroke:color,'stroke-width':width,'vector-effect':'non-scaling-stroke'});
      }
      function cropView(box,label){
        if(!box)return el('p',{class:'recognition-missing'},'画像領域なし');
        return painter([box[0],box[1],box[2]-box[0],box[3]-box[1]],label);
      }
      function render(){
        const selected=row.methods[method];
        const full=painter(null,'補正後の原稿全体と選択領域');
        if(showRegions){
          const boxKey=['D','E','F'].includes(method)?'combined_box':'ocr_box';
          for(const item of index.cases){
            if(item.page===row.page && item.id!==row.id && item[boxKey]){
              full.append(outline(item[boxKey],'#657775',.6));
            }
          }
        }
        const reference=row.methods.G.status==='confirmed'?row.methods.G.box:row.proxy_box;
        if(reference)full.append(outline(reference,'#785998',1.5));
        if(row.methods.B.box)full.append(outline(row.methods.B.box,recognitionColors.B,2));
        if(selected.box)full.append(outline(selected.box,recognitionColors[method],3));
        const right=el('div',{class:'recognition-active'});
        const detail=cropView(selected.box,'選択方式の文字領域');
        right.append(el('h4',{},`${recognitionNames[method]} · ${selected.char??'—'}`),detail,
          el('p',{class:'analysis-sub'},recognitionStatus[selected.status]||`採用スコア ${recNumber(selected.quality)}`));
        large.replaceChildren(full,right);
        frame.textContent=`${row.writer} · ${row.id} · ${row.fold==='test'?'評価':'検証'} · 公開転記 ${row.expected??'—'} · ${record.review?.confirmed?'紫は人手確認枠':row.proxy_box?'紫は公開転記から推定した未確認枠':'比較用の参照枠なし'}`;
        current.textContent=selected.box?`補正座標の枠 ${selected.box.join(' / ')} px`:'文字領域が取得できていません。';
        strips.replaceChildren(...Object.entries(row.methods).sort().map(([code,token])=>{
          const tile=auditTile(`${recognitionNames[code]} · ${token.char??'—'}`,
            cropView(token.box,`${recognitionNames[code]}の切り出し`),
            recognitionStatus[token.status]||(token.adopted?'採用候補':'要確認'));
          tile.classList.toggle('recognition-selected',code===method);
          return tile;
        }));
        const common=row.teacher_box||row.proxy_box;
        overlay.replaceChildren();
        for(const code of Object.keys(recognitionNames)){
          const output=row.teacher[code];
          if(!common || !output){
            overlay.append(auditTile(recognitionNames[code],el('p',{class:'recognition-missing'},'教師軌跡なし')));
            continue;
          }
          const svg=cropView(common,`${recognitionNames[code]}の教師ストローク`);
          const scale=Math.max(common[2]-common[0],common[3]-common[1]);
          for(const stroke of output.lines){
            svg.append(sv('polyline',{points:stroke.map(p=>[p[0]+common[0],p[1]+common[1]].join(',')).join(' '),
              fill:'none',stroke:recognitionColors[code],'stroke-width':scale*.018,opacity:alpha,'stroke-linecap':'round'}));
          }
          overlay.append(auditTile(recognitionNames[code],svg,`原稿インクIoU ${recNumber(output.scores.ink_iou)}`));
        }
        const ranked=selected.alternatives||[];
        stats.replaceChildren(el('h4',{},'画像候補と文脈スコア'),
          ranked.length?auditTable(['文字','行認識確率','切り出し再認識確率','画像スコア','文脈差','合成スコア','変更候補'],
            ranked.map(x=>[x.char,recNumber(x.line),recNumber(x.crop),recNumber(x.image),
              recNumber(x.context),recNumber(x.score),x.eligible?'可':'保留'])):
            el('p',{class:'analysis-sub'},'この方式・領域の認識候補はありません。')
        );
      }
      chooser.onchange=()=>{method=chooser.value;render();};
      opacity.oninput=()=>{alpha=Number(opacity.value);render();};
      regions.onchange=()=>{showRegions=regions.checked;render();};
      const controls=el('div',{class:'audit-toolbar'});
      controls.append(field('比較する方式',chooser),field('教師ストロークの透明度',opacity),field('ページ上の文字枠を表示',regions));
      const raw=el('details');
      const rawImage=el('img',{src:`/phase31/pages/${row.page}/original.png`,alt:'補正前の元原稿',loading:'lazy',class:'recognition-original'});
      raw.append(el('summary',{},'元原稿を開く'),rawImage);
      const g=row.methods.G;
      if(row.expected!==null){
        const text=el('input',{type:'text',value:g.char||'','aria-label':'人手確認の文字'});
        const inputs=(g.box||['','','','']).map((n,i)=>el('input',{type:'number',value:n,'aria-label':['左 x','上 y','右 x','下 y'][i]}));
        const checked=el('input',{type:'checkbox','aria-label':'原稿を見て確認済み'});checked.checked=g.status==='confirmed';
        const message=el('p',{role:'status',class:'status'});
        const form=el('div',{class:'analysis-filters'});
        form.append(field('原稿に見える文字',text),...inputs.map((input,i)=>field(['左 x','上 y','右 x','下 y'][i],input)));
        const check=el('label');check.append(checked,document.createTextNode('原稿を見て文字と枠を確認した'));
        const buttons=el('div',{class:'analysis-downloads'});
        buttons.append(button('選択方式の値を入力欄に移す',{},()=>{
          const selected=row.methods[method];
          if(selected.box){
            text.value=selected.char||'';
            inputs.forEach((input,i)=>input.value=selected.box[i]);
            checked.checked=false;
          }
        }),button('レビューを保存',{},async()=>{
          if(message.dataset.busy==='true')return;
          message.dataset.busy='true';
          try{
            if(inputs.some(i=>!i.value.trim()))throw Error('枠の4座標を入力してください');
            const response=await api('/api/phase32/review',{
              id:row.id,revision:record.revision,character:text.value,box:inputs.map(i=>Number(i.value)),
              confirmed:checked.checked
            });
            if(review.isConnected){show(response);content.querySelector('.audit-review').open=true;}
          }catch(e){status(message,e.message,true);}
          finally{message.dataset.busy='false';}
        }));
        review.append(el('summary',{},'ラベルと文字領域を人手確認'),form,check,buttons,message);
      }
      render();
      content.replaceChildren(frame,controls,large,current,raw,el('h3',{},'方式別の切り出し'),strips,
        stats,el('h3',{},'固定した推定方式で生成した教師ストローク'),overlay,review);
    }

    const details=el('details');
    details.append(el('summary',{},'検証・評価の集計'),auditTable(
      ['集合','方式','CER','Top-5','採用候補率','確認済み枠IoU'],
      index.summary.map(r=>[r.fold,r.method,recNumber(r.cer),recNumber(r.line_top5),
        recNumber(r.adoption_rate),recNumber(r.region_iou)])
    ));
    root.append(details);
    const files=el('div',{class:'analysis-downloads'});
    for(const [id,title] of [['summary','方式別'],['characters','文字別'],['writers','筆記者別'],['teacher-audit','教師品質'],['forced-alignment','既知転記'],['review-queue','確認対象']]){
      files.append(el('a',{href:`/phase32/tables/${id}.csv`,download:`${id}.csv`},title+' CSV'));
    }
    root.append(files);
    filter(true);
  }).catch(e=>{if(ticket===epoch)status(notice,e.message,true);});
}
