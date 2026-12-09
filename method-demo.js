(() => {
  const root = document.querySelector('#demo');
  const el = selector => root.querySelector(selector);
  const all = selector => [...root.querySelectorAll(selector)];
  const app = el('.diagram-app');
  const narrow = matchMedia('(max-width: 680px)');
  const wide = matchMedia('(min-width: 1100px)');
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');

  // Word, two-dimensional key, two-dimensional value. Positions stay distinct even for repeated words.
  const tokens = [
    ['Before', [.1,-.4], [.3,.1]], ['leaving', [.6,.2], [.2,.8]], ['home', [.5,.7], [.6,.3]],
    [',', [-.4,.2], [.1,.2]], ['Maya', [.8,.3], [.7,.1]], ['hid', [2.05,-.15], [.5,.6]],
    ['the', [-.1,.1], [.1,.4]], ['brass', [1.92,.38], [.8,.2]], ['key', [1.6,1.4], [.9,.3]],
    ['inside', [.4,.8], [.2,.7]], ['a', [.2,.1], [.3,.3]], ['red', [-.2,2.1], [.7,.4]],
    ['box', [1.2,2.1], [.3,.9]], ['on', [.2,.5], [.2,.4]], ['the', [.0,-.2], [.1,.5]],
    ['shelf', [1.60,1.30], [.2,.8]], ['.', [-.4,-.5], [.1,.1]], ['That', [.3,.1], [.3,.4]],
    ['evening', [.7,.4], [.5,.5]], ['she', [.6,.3], [.6,.1]], ['came', [.2,.6], [.2,.5]],
    ['back', [.4,.4], [.4,.2]], ['to', [-.1,.2], [.2,.1]], ['unlock', [.9,.7], [.9,.2]],
    ['the', [.1,-.3], [.3,.1]], ['front', [.7,.6], [.4,.7]], ['door', [1.1,.7], [.8,.4]],
    ['but', [-.3,-.1], [.2,.2]], ['could', [.3,-.4], [.3,.6]], ['not', [-.4,-.2], [.4,.5]],
    ['find', [.6,.9], [.6,.7]], ['it', [.7,.4], [.5,.4]]
  ].map(([word,key,value],id)=>({id,word,key,value}));
  const ids = tokens.map(t=>t.id);
  const last = ids.at(-1);
  const settings = {capacity:3,k:3, r:2, window:3, threshold:.85};
  const dot = (a,b) => a.reduce((sum,x,i)=>sum+x*b[i],0);
  const cosine = (a,b) => dot(a,b)/(Math.hypot(...a)*Math.hypot(...b));
  const order = (a,b) => b.score-a.score || a.id-b.id;
  const pretty = (x,places=2) => Number(x.toFixed(places)).toFixed(places);
  const short = x => String(Number(x.toFixed(2)));
  const vector = v => '['+v.map(short).join(', ')+']';
  const qword = id => '“'+tokens[id].word+'”';
  function rank(query,candidates) {
    return candidates.map(id=>({id,score:dot(query,tokens[id].key)/Math.sqrt(query.length)})).sort(order);
  }
  function attend(query,candidates) {
    const scores=rank(query,candidates), top=scores.slice(0,settings.k);
    const mass=top.map(x=>Math.exp(x.score-top[0].score));
    const denom=mass.reduce((a,b)=>a+b,0);
    const winners=top.map((x,i)=>({...x,weight:mass[i]/denom}));
    const output=[0,0];
    for(const {id,weight} of winners) tokens[id].value.forEach((v,j)=>output[j]+=weight*v);
    return {scores,byId:new Map(scores.map(x=>[x.id,x.score])),winners,output};
  }
  const normalize = q => q.map(x=>x/Math.hypot(...q));
  const sortedIds = values => [...values].sort((a,b)=>a-b);
  // The final three prompt positions seed a single head's FIFO in chronological order.
  const prompt = ids.slice(0,-1);
  const seedQueries = [[1,.30],[-1,.15],[.38,1]];
  const memory = prompt.slice(-settings.capacity).map((id,i)=>{
    const query=seedQueries[i], ranked=rank(query,ids.slice(0,id+1));
    return {id,query,unit:normalize(query),ranked,support:sortedIds(ranked.slice(0,settings.k).map(x=>x.id))};
  });
  function compute(mode) {
    const query=mode==='fallback'?[-.65,-1]:[1,1];
    const matches=memory.map(row=>({...row,score:cosine(query,row.query)})).sort(order);
    const reuse=mode!=='refresh' && matches[0].score>=settings.threshold;
    const nearest=matches.slice(0,settings.r).sort((a,b)=>a.id-b.id);
    const past=[...new Set(nearest.flatMap(x=>x.support))].sort((a,b)=>a-b);
    const recent=ids.slice(-settings.window);
    const candidates=reuse?[...new Set([...past,...recent])].sort((a,b)=>a-b):ids;
    return {query,matches,reuse,nearest,past,recent,candidates,exact:attend(query,ids),retopk:attend(query,candidates)};
  }

  let mode='reuse', data=compute(mode), phase=0, playing=false;
  const phaseDuration=5200;
  let playbackRate=1, phaseTime=0, clockStarted=null, tick=0, canResume=false;
  let inspected=12, page=1, expanded=false;
  const chip=(id,attr='',type='')=>'<span class="word-chip '+type+'" '+attr+' data-id="'+id+'">'+tokens[id].word+'</span>';
  const list=(items,attr,type)=>items.map(id=>chip(id,attr,type)).join('');

  function groupsOf(items,size) {
    return Array.from({length:Math.ceil(items.length/size)},(_,i)=>items.slice(i*size,(i+1)*size));
  }
  function drawMap() {
    const paged=narrow.matches&&!expanded;
    const visible=paged?ids.slice(page*8,page*8+8):ids;
    const size=wide.matches?16:narrow.matches?4:8;
    el('#comparison-rows').innerHTML=groupsOf(visible,size).map(group=>{
      const columns=group.map(id=>'minmax(0,'+(.9+tokens[id].word.length*.13)+'fr)').join(' ');
      const line=(name,path)=>'<div class="map-label">'+name+'</div>'+group.map(id=>{
        const score=path.byId.get(id);
        return '<span class="score-cell '+(score===undefined?'skipped':'scored')+'" data-id="'+id+'" data-route="'+name+'" title="Position '+(id+1)+', '+tokens[id].word+'">'+(score===undefined?'—':pretty(score))+'</span>';
      }).join('');
      return '<div class="numeric-map" style="--word-columns:'+columns+'"><span class="map-label pos-label">Position</span>'+
        group.map(id=>'<button type="button" class="token-choice" data-inspect="'+id+'" aria-label="Inspect position '+(id+1)+', '+tokens[id].word+'" aria-pressed="'+(id===inspected)+'"><small>'+(id+1)+'</small><b>'+tokens[id].word+'</b></button>').join('')+
        line('Exact Top-K',data.exact)+line('ReTopK',data.retopk)+'</div>';
    }).join('');
    el('.map-pager').hidden=!narrow.matches;
    el('#map-prev').disabled=expanded||page===0; el('#map-next').disabled=expanded||page===3;
    el('#map-range').textContent=expanded?'1–32':(page*8+1)+'–'+(page*8+8)+' of 32';
    el('#map-all').textContent=expanded?'Show 8':'Show all 32';
    markColumn();
  }
  function markColumn() {
    all('[data-inspect]').forEach(b=>b.setAttribute('aria-pressed',String(+b.dataset.inspect===inspected)));
    all('.score-cell').forEach(node=>node.classList.toggle('inspected',+node.dataset.id===inspected));
  }
  function inspect(id) {
    inspected=id;markColumn();
    const {word,key}=tokens[id], score=data.exact.byId.get(id), reuseScore=data.retopk.byId.get(id);
    const term=(a,b)=>(a<0?'('+short(a)+')':short(a))+' × '+(b<0?'('+short(b)+')':short(b));
    const eq='('+term(data.query[0],key[0])+' + '+term(data.query[1],key[1])+') / √2 = '+Number(dot(data.query,key).toFixed(4))+' / √2 ≈ <b>'+pretty(score)+'</b>';
    el('#dot-inspector').innerHTML='<div class="dot-token"><b>'+word+'</b><span>Position '+(id+1)+'</span></div><div class="dot-math">'+
      '<span>Query '+vector(data.query)+' · Key '+vector(key)+'</span><div>'+eq+'</div></div><div class="dot-verdict"><div>Exact Top-K <b>'+pretty(score)+'</b></div>'+
      '<div>ReTopK <b>'+(reuseScore===undefined?'Skipped':pretty(reuseScore))+'</b></div></div>';
  }
  function formatOutput(output) {return '['+output.map(x=>pretty(x)).join(', ')+']';}
  function drawLane(name,path,kind) {
    const best=path.winners[0], weights=path.winners;
    const exponent=x=>'e<sup>'+pretty(x.score)+'</sup>';
    const rows=weights.map(({id,score,weight})=>'<tr data-winner="'+id+'"><th scope="row">'+tokens[id].word+'</th><td>'+pretty(score)+'</td>'+
      '<td><span class="mass-bar"><i style="width:'+(100*weight)+'%"></i><b>'+pretty(100*weight,1)+'%</b></span></td><td>'+vector(tokens[id].value)+'</td></tr>').join('');
    const mix=weights.map(({id,weight})=>'<span class="mix-term">'+pretty(weight,3)+' × '+vector(tokens[id].value)+'</span>').join('<span> + </span>');
    const partial=[0,0];
    const steps=weights.map(({id,weight})=>{
      tokens[id].value.forEach((v,j)=>partial[j]+=weight*v);
      return '<span class="sum-stop"><small>+ '+tokens[id].word+'</small><b>'+formatOutput(partial)+'</b></span>';
    });
    return '<article class="calc-lane '+kind+'"><header><h4>'+name+'</h4><span>'+path.scores.length+' scored · 3 retained</span></header>'+
      '<table><thead><tr><th scope="col">Token</th><th scope="col">Score</th><th scope="col">Weight</th><th scope="col">Value</th></tr></thead><tbody>'+rows+'</tbody></table>'+
      '<div class="soft-example"><span>Softmax for '+qword(best.id)+'</span><div>'+exponent(best)+' / ('+weights.map(exponent).join(' + ')+') ≈ <b>'+pretty(best.weight,3)+'</b></div></div>'+
      '<div class="mix-example"><span>Weighted sum</span><div class="mix-line">'+mix+'</div><div class="output-line">Head output ≈ <output>'+formatOutput(path.output)+'</output></div><div class="sum-trace"><span>Running sum</span><div>'+steps.join('<i aria-hidden="true">→</i>')+'</div></div></div></article>';
  }
  function renderCalculations() {
    const {exact,retopk}=data;
    el('#calc-lanes').innerHTML=drawLane('Exact Top-K',exact,'exact')+drawLane('ReTopK',retopk,'retopk');
    el('#saved-pair').innerHTML=chip(last,'data-saved-query','current')+'<span aria-label="points to">→</span>'+list(retopk.winners.map(x=>x.id),'data-saved','selected');
  }

  const stages = [
    ['KV addresses','Index each token'],
    ['Past Top-K','Select three past positions'],
    ['Fill cache','Store each query and its indices'],
    ['Match queries','Compare queries by cosine similarity'],
    ['Read indices','Read both matching rows'],
    ['Merge','Deduplicate the candidate indices'],
    ['Score keys','Score with the current query'],
    ['Softmax','Weight the top three'],
    ['Mix values','Sum the weighted values'],
    ['Write back','Replace the oldest query with “it”']
  ];
  const endPhase=stages.length-1;
  let pastIndex=0, address=8, writes=3;
  const activeStages=()=>data.reuse?stages.map((_,i)=>i):[0,1,2,3,6,7,8,9];
  const pin=(id,attr='',kind='')=>'<button type="button" class="index-pin '+kind+'" data-address="'+id+'" '+attr+' aria-label="Inspect KV address '+(id+1)+', '+tokens[id].word+'">#'+(id+1)+'</button>';
  const pins=(arr,attr='',kind='')=>arr.map(id=>pin(id,attr,kind)).join('');
  const resultIds=()=>data.retopk.winners.map(w=>w.id);
  function renderNavigation() {
    el('#scene-nav').innerHTML=stages.map(([label],i)=>
      '<button type="button" data-jump="'+i+'" '+(activeStages().includes(i)?'':'disabled')+'>'+label+'</button>').join('');
  }
  function kvRole(id) {
    if(phase===1)return memory[pastIndex].support.includes(id)?'chosen':id>memory[pastIndex].id?'future':'';
    if(phase===4)return data.past.includes(id)?'chosen':'';
    if(phase===5||phase===6)return data.candidates.includes(id)?(data.recent.includes(id)&&data.reuse?'recent-slot':'chosen'):'';
    if(phase>=7)return resultIds().includes(id)?'chosen':'';
    return '';
  }
  function drawRail() {
    const prefill=phase<3;
    el('#kv-count').textContent=(prefill?'31':'32')+' positions';
    el('#kv-rail').innerHTML=tokens.map(t=>{
      const future=prefill&&t.id===last;
      const historical=phase===1?memory[pastIndex].ranked.find(x=>x.id===t.id):null;
      return '<button type="button" data-slot="'+t.id+'" class="kv-slot '+kvRole(t.id)+'" '+(future?'disabled ':'')+
        'aria-label="Address '+(t.id+1)+', '+(future?'next decode token':t.word)+'"><small>#'+(t.id+1)+'</small><b>'+(future?'next':t.word)+'</b>'+(historical?'<span class="past-score">'+pretty(historical.score)+'</span>':'')+'</button>';
    }).join('');
    readAddress(address);
  }
  function readAddress(id) {
    address=id;
    all('[data-slot]').forEach(n=>n.setAttribute('aria-pressed',String(+n.dataset.slot===id)));
    all('.index-pin').forEach(n=>n.classList.toggle('traced',+n.dataset.address===id));
    const t=tokens[id];
    el('#kv-reader').innerHTML='<b>#'+(id+1)+' '+t.word+'</b><span>Key <strong>'+vector(t.key)+'</strong></span><span>Value <strong>'+vector(t.value)+'</strong></span>';
  }
  function drawQueue() {
    const now={id:last,unit:normalize(data.query),support:sortedIds(resultIds())};
    const rows=phase<2?[]:phase===2?memory.slice(0,writes):phase===endPhase?[...memory.slice(1),now]:memory;
    el('#queue-rows').innerHTML=Array.from({length:settings.capacity},(_,i)=>{
      const row=rows[i];
      if(!row)return '<div class="queue-row vacant"><span>Row '+(i+1)+'</span><span>Empty</span><span>—</span></div>';
      const hit=data.reuse&&phase>=3&&phase<9&&data.nearest.some(x=>x.id===row.id);
      return '<div class="queue-row '+(hit?'match ':'')+(row.id===last?'appended':'')+'" data-record="'+row.id+'"><span><small>Row '+(i+1)+'</small><b>'+tokens[row.id].word+' <em>@'+(row.id+1)+'</em></b></span><span class="unit">'+vector(row.unit)+'</span><span class="stored">'+pins(row.support,'data-stored')+'</span></div>';
    }).join('');
    el('#queue-count').textContent=rows.length+' / '+settings.capacity+' rows · FIFO';
  }
  function opLine(label,html){return '<div class="op-line"><span>'+label+'</span><div>'+html+'</div></div>';}
  function drawOperation() {
    const past=memory[pastIndex], selected=past.ranked.slice(0,settings.k);
    let html='';
    if(phase===0){
      html=opLine('“the” at',pins(ids.filter(id=>tokens[id].word==='the'),'','repeat'));
    }else if(phase===1){
      html='<div class="history-tabs"><span>Historical query</span>'+memory.map((m,i)=>'<button type="button" data-history="'+i+'" aria-pressed="'+(i===pastIndex)+'">'+tokens[m.id].word+' @'+(m.id+1)+'</button>').join('')+'</div>'+
        opLine('Top 3 of '+(past.id+1)+' keys',selected.map(w=>'<span class="rank-item">'+pin(w.id,'data-peak')+' '+tokens[w.id].word+' <b>'+pretty(w.score)+'</b></span>').join('<i>›</i>'))+
        '<p>q = '+vector(past.query)+' · score = q · k / √2</p>';
    }else if(phase===2){
      html='<div class="build-legend">Query → unit query · KV indices</div><div class="build-records">'+memory.map((m,i)=>'<div class="build-write" data-write="'+m.id+'"><b>'+(i+1)+' · '+tokens[m.id].word+'</b><span>'+vector(m.query)+' <i>→</i> '+vector(m.unit)+'</span><span>'+pins(m.support,'data-seed')+'</span></div>').join('')+'</div>'+
        '<div class="write-controls"><span>Writes</span>'+[0,1,2,3].map(i=>'<button type="button" data-writes="'+i+'" aria-label="Inspect after '+i+' writes">'+i+'</button>').join('')+'</div>';
    }else if(phase===3){
      if(mode==='refresh'){
        html=opLine('Scheduled refresh','<strong>Exact Top-K · 32 keys</strong>');
      }else{
        html=opLine('Normalize “it”',vector(data.query)+' <i>→</i> <strong>'+vector(normalize(data.query))+'</strong>')+
          '<div class="similarities">'+data.matches.map(m=>'<span data-cos="'+m.id+'">'+tokens[m.id].word+' <b>'+pretty(m.score)+'</b></span>').join('')+'</div>'+
          '<p>Max cosine: '+vector(normalize(data.query))+' · '+vector(data.matches[0].unit)+' ≈ '+pretty(data.matches[0].score)+(data.reuse?' ≥ 0.85 → reuse':' &lt; 0.85 → Exact Top-K')+'</p>';
      }
    }else if(phase===4){
      html=data.nearest.map(m=>opLine('Row '+(memory.findIndex(x=>x.id===m.id)+1)+' · '+tokens[m.id].word,pins(m.support,'data-copy'))).join('');
    }else if(phase===5){
      html=opLine('Copied positions',data.nearest.map(m=>'<span class="addr-group">'+pins(m.support,'data-raw')+'</span>').join('<i>+</i>'))+
        opLine('Recent window',pins(data.recent,'data-raw','recent'))+
        opLine(data.candidates.length+' unique indices',pins(data.candidates,'data-unique','unique'));
    }else if(phase===6){
      html=opLine('Positions to score',data.reuse?pins(data.candidates,'data-fetch','unique'):'<strong>All 32 addresses</strong>');
    }else if(phase===7||phase===8){
      html=['exact','retopk'].map(k=>opLine(k==='exact'?'Exact Top-K':'ReTopK',data[k].winners.map(w=>'<span class="rank-item">'+pin(w.id,'data-mix')+' '+tokens[w.id].word+' <b>'+pretty(w.weight*100,1)+'%</b></span>').join('')+(phase===8?'<i>→</i><strong>'+formatOutput(data[k].output)+'</strong>':''))).join('');
    }else{
      const fifo=rows=>rows.map(id=>'<span class="fifo-chip" data-fifo="'+id+'">'+tokens[id].word+' @'+(id+1)+'</span>').join('<i>›</i>');
      html=opLine('Before',fifo(memory.map(x=>x.id)))+
        opLine('After',fifo([...memory.slice(1).map(x=>x.id),last]))+
        opLine('New record',vector(normalize(data.query))+' <i>→</i> '+pins(sortedIds(resultIds()),'data-new-index','unique'));
    }
    el('#operation').innerHTML=html;
  }
  function drawScene() {
    el('#stage-clock').textContent=(phase<3?'Prefill':'Decode #32')+' · '+(activeStages().indexOf(phase)+1)+'/'+activeStages().length;
    el('#stage-title').textContent=phase===3 && mode==='refresh'?'Run an exact refresh':stages[phase][1];
    drawOperation();drawQueue();drawRail();
  }
  function controls() {
    app.dataset.phase=String(phase);
    all('[data-jump]').forEach(b=>{
      if(+b.dataset.jump===phase)b.setAttribute('aria-current','step');else b.removeAttribute('aria-current');
    });
    el('#diagram-play').textContent=playing?'Ⅱ Pause':phase===endPhase?'↻ Replay':'▶ Play';
    el('#diagram-back').disabled=phase===0;el('#diagram-next').disabled=phase===endPhase;
  }

  let motions=[];
  function track(animation){
    animation.playbackRate=playbackRate;
    motions.push(animation);
  }
  function clearMotion(){
    motions.forEach(m=>m.cancel());motions=[];all('.travel-word').forEach(n=>n.remove());
  }
  function fly(from,to,id,delay,type){
    if(!from||!to)return;
    const a=from.getBoundingClientRect(),b=to.getBoundingClientRect(),frame=app.getBoundingClientRect();
    const x=a.left+a.width/2,y=a.top+a.height/2,dx=b.left+b.width/2-x,dy=b.top+b.height/2-y;
    const node=document.createElement('span');node.textContent=type==='index-flight'?'#'+(id+1):tokens[id].word;node.className='travel-word '+type;
    node.setAttribute('aria-hidden','true');node.style.left=(x-frame.left)+'px';node.style.top=(y-frame.top)+'px';app.append(node);
    const at=(x,y)=>'translate(-50%, -50%) translate('+x+'px,'+y+'px)';
    const m=node.animate([{transform:at(0,0),opacity:0},{transform:at(0,0),opacity:1,offset:.10},
      {transform:at(dx,dy),opacity:1,offset:.90},{transform:at(dx,dy),opacity:0}],{duration:850,delay,fill:'both',easing:'ease-in-out'});
    m.onfinish=()=>node.remove();track(m);
  }
  function fillQueue(count,animate=false){
    writes=count;drawQueue();readAddress(address);
    all('[data-writes]').forEach(b=>b.setAttribute('aria-pressed',String(+b.dataset.writes===writes)));
    if(!animate||!count)return;
    const m=memory[count-1], row=el('[data-record="'+m.id+'"]');
    track(row.animate([{opacity:0,transform:'translateY(6px)'},{opacity:1,transform:'none'}],{duration:400}));
    m.support.forEach((id,j)=>fly(el('[data-write="'+m.id+'"] [data-address="'+id+'"]'),row.querySelector('[data-address="'+id+'"]'),id,j*65,'index-flight'));
  }
  function animatePhase() {
    clearMotion();
    if(reduced.matches||!Element.prototype.animate)return;
    function motion(node,frames,duration,delay=0){
      if(node)track(node.animate(frames,{duration,delay,fill:'backwards',easing:'ease-in-out'}));
    }
    const reveal=[{opacity:0,transform:'translateY(6px)'},{opacity:1,transform:'none'}];
    const pulse=node=>motion(node,[{outline:'2px solid transparent'},{outline:'2px solid #d29839',offset:.45},{outline:'2px solid transparent'}],850);
    if(phase===0)all('[data-slot]:not(:disabled)').forEach((n,i)=>motion(n,reveal,250,i*30));
    if(phase===1)all('[data-peak]').forEach((n,i)=>fly(el('[data-slot="'+n.dataset.address+'"]'),n,+n.dataset.address,180*i,'index-flight'));
    if(phase===2)fillQueue(0);
    if(phase===3){
      pulse(el('[data-slot="'+last+'"]'));
      if(mode!=='refresh')data.matches.forEach((m,i)=>{
        fly(el('[data-slot="'+last+'"]'),el('[data-record="'+m.id+'"] .unit'),last,i*220,'current');
        motion(el('[data-cos="'+m.id+'"]'),reveal,500,480+i*220);
      });
    }
    if(phase===4)data.nearest.forEach((m,i)=>m.support.forEach((id,j)=>{
      const target=all('#operation .op-line')[i].querySelector('[data-address="'+id+'"]');
      fly(el('[data-record="'+m.id+'"] [data-address="'+id+'"]'),target,id,i*380+j*95,'index-flight');
    }));
    if(phase===5)all('[data-raw]').forEach((n,i)=>fly(n,el('[data-unique][data-address="'+n.dataset.address+'"]'),+n.dataset.address,100*i,'index-flight'));
    if(phase===6){
      all('[data-fetch]').forEach((n,i)=>fly(n,el('[data-slot="'+n.dataset.address+'"]'),+n.dataset.address,100*i,'index-flight'));
      for(const route of ['Exact Top-K','ReTopK'])all('.scored[data-route="'+route+'"]').forEach((n,i)=>motion(n,reveal,340,65*i));
    }
    if(phase===7)all('.mass-bar i').forEach((n,i)=>motion(n,[{transform:'scaleX(0)'},{transform:'scaleX(1)'}],720,i%3*180));
    if(phase===8)all('.calc-lane').forEach(lane=>{
      lane.querySelectorAll('.mix-term').forEach((n,i)=>motion(n,reveal,450,650*i));
      lane.querySelectorAll('.sum-stop').forEach((n,i)=>motion(n,reveal,450,650*i+150));
      motion(lane.querySelector('output'),reveal,450,1900);
    });
    if(phase===9){
      const rows=all('.queue-row'), height=rows[0].getBoundingClientRect().height;
      rows.slice(0,2).forEach(n=>motion(n,[{transform:'translateY('+height+'px)',opacity:.45},{transform:'none',opacity:1}],720));
      motion(rows[2],reveal,550,700);
      const departing=el('[data-fifo="'+memory[0].id+'"]');
      motion(departing,[{background:'#f7cfba'},{opacity:.35,transform:'translateY(-5px)'}],750);
      resultIds().forEach((id,i)=>fly(el('[data-new-index][data-address="'+id+'"]'),rows[2].querySelector('[data-address="'+id+'"]'),id,650+120*i,'index-flight'));
    }
  }
  function show(next,follow=false){
    stopClock();
    phaseTime=0;canResume=false;phase=next;writes=settings.capacity;
    const targets=[8,memory[pastIndex].support[0],memory[0].support[0],last,8,8,inspected,resultIds()[0],resultIds()[0],memory[0].id];
    address=targets[phase];drawScene();controls();if(phase===2&&reduced.matches)fillQueue(writes);
    if(follow){
      const target=phase===6?el('.comparison'):phase===7?el('.calc-results'):phase===8?el('.calc-lane .mix-example'):el('.cache-scene');
      const rect=target.getBoundingClientRect(),top=el('.diagram-controls').offsetHeight+(document.querySelector('.site-nav')?.offsetHeight||0)+8;
      if(rect.top<top||rect.top>innerHeight*.65)scrollBy({top:rect.top-top-6,behavior:reduced.matches?'instant':'smooth'});
    }
    animatePhase();
    startClock();
  }
  // Step changes and individual cache writes use the same amount of walkthrough time at every speed.
  function elapsed(){
    return phaseTime+(clockStarted===null?0:(performance.now()-clockStarted)*playbackRate);
  }
  function stopClock(){
    phaseTime=elapsed();
    clockStarted=null;
    clearTimeout(tick);
  }
  function nextWriteTime(){
    if(phase===2 && writes<settings.capacity && !reduced.matches && Element.prototype.animate)return 200+writes*1050;
    return Infinity;
  }
  function schedule(){
    const next=Math.min(nextWriteTime(),playing?phaseDuration:Infinity);
    if(Number.isFinite(next))tick=setTimeout(advance,Math.max(0,Math.ceil((next-elapsed())/playbackRate)));
  }
  function advance(){
    const time=elapsed();
    while(nextWriteTime()<=time)fillQueue(writes+1,true);
    if(playing && time>=phaseDuration){
      const next=adjacent(1);
      if(next===endPhase)playing=false;
      show(next,true);
    }else schedule();
  }
  function startClock(){
    clockStarted=performance.now();
    schedule();
  }
  function pause(){
    if(playing)canResume=true;
    stopClock();playing=false;
    motions.forEach(m=>{if(m.playState==='running')m.pause();});
    controls();
  }
  function adjacent(direction){
    const seq=activeStages();
    return seq[Math.max(0,Math.min(seq.length-1,seq.indexOf(phase)+direction))];
  }
  function manual(next,follow){pause();show(next,follow);}
  el('#diagram-play').addEventListener('click',()=>{
    if(playing){pause();return;}
    playing=true;
    if(canResume){
      canResume=false;
      motions.forEach(m=>{if(m.playState==='paused')m.play();});
      controls();startClock();
    }else show(phase===endPhase?0:phase,true);
  });
  el('#diagram-rate').addEventListener('change',event=>{
    const running=clockStarted!==null;
    stopClock();
    playbackRate=Number(event.target.value);
    for(const motion of motions){
      if(motion.playState==='running' || motion.playState==='paused')motion.updatePlaybackRate(playbackRate);
    }
    if(running)startClock();
  });
  el('#diagram-next').addEventListener('click',()=>manual(adjacent(1),true));
  el('#diagram-back').addEventListener('click',()=>manual(adjacent(-1),true));
  root.addEventListener('click',e=>{
    const jump=e.target.closest('[data-jump]');
    if(jump){manual(+jump.dataset.jump,!jump.closest('.cache-scene'));return;}
    const write=e.target.closest('[data-writes]');
    if(write){pause();canResume=false;clearMotion();fillQueue(+write.dataset.writes);return;}
    const history=e.target.closest('[data-history]');
    if(history){pastIndex=+history.dataset.history;manual(1,false);return;}
    const ref=e.target.closest('[data-address],[data-slot]');
    if(ref && !ref.disabled){
      pause();clearMotion();
      const id=+(ref.dataset.address??ref.dataset.slot);
      readAddress(id);
      if(phase>=6){page=Math.floor(id/8);drawMap();inspect(id);}
    }
  });
  el('#scene-nav').addEventListener('keydown',e=>{
    if(!['ArrowLeft','ArrowRight','Home','End'].includes(e.key))return;
    e.preventDefault();
    const seq=activeStages(),next=e.key==='Home'?0:e.key==='End'?endPhase:adjacent(e.key==='ArrowRight'?1:-1);
    if(seq.includes(next)){manual(next,false);el('#scene-nav [data-jump="'+next+'"]').focus();}
  });
  function reset(){
    data=compute(mode);pastIndex=0;renderNavigation();renderCalculations();drawMap();inspect(inspected);
    el('#work-count').innerHTML='Exact Top-K <b>32</b> <span>·</span> ReTopK <b>'+data.candidates.length+'</b> query–key dot products';
    show(0);
  }

  el('#scenario').addEventListener('change',e=>{pause();mode=e.target.value;reset();});
  el('#comparison-rows').addEventListener('click',e=>{const b=e.target.closest('[data-inspect]');if(b){pause();inspect(+b.dataset.inspect);if(phase>=3)readAddress(inspected);}});
  function switchPage(next){
    page=next;drawMap();inspect(page*8);el('#map-range').textContent=(page*8+1)+'–'+(page*8+8)+' of 32';
  }
  el('#map-prev').addEventListener('click',()=>switchPage(page-1));
  el('#map-next').addEventListener('click',()=>switchPage(page+1));
  el('#map-all').addEventListener('click',()=>{expanded=!expanded;page=Math.floor(inspected/8);drawMap();});
  const resizeMap=()=>{clearMotion();page=Math.floor(inspected/8);drawMap();};
  narrow.addEventListener('change',resizeMap);wide.addEventListener('change',resizeMap);
  function sizeToolbar(){
    const nav=document.querySelector('.site-nav');
    if(nav)root.style.setProperty('--demo-nav-height',nav.offsetHeight+'px');
  }
  sizeToolbar();if('ResizeObserver' in window)new ResizeObserver(sizeToolbar).observe(document.querySelector('.site-nav'));
  reduced.addEventListener('change',()=>{if(reduced.matches){pause();clearMotion();if(phase===2)fillQueue(settings.capacity);}});
  document.addEventListener('visibilitychange',()=>{if(document.hidden)pause();});
  if('IntersectionObserver' in window)new IntersectionObserver(([e])=>{if(!e.isIntersecting&&playing)pause();}).observe(app);
  el('.scenario-label').hidden=false;app.hidden=false;reset();
})();
