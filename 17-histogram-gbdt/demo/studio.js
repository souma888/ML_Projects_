
const workspace = document.querySelector('#workspace');
const titles = {
  dataset: ['Dataset', 'Plot either feature against the target, or open the table to see the individual rows.'],
  lab: ['Histogram Lab', 'Move the split slider to see which rows go to each child.'],
  tree: ['Tree Builder', 'Click Grow next split to split the leaf that gives the biggest drop in training loss.'],
  algorithm: ['Inside the Algorithm', 'Switch builders and watch what happens to the work and the resulting histograms.'],
  speed: ['Speed Explorer', 'Pick a dataset and split to see the fit times recorded on that run.']
};
const state = {sample:'step', measure:'residual', feature:0, bins:8, min:5, penalty:1, cutoff:null, depth:3, steps:0,
  method:'subtract', dataset:'sgemm', seed:29, threads:4};
const sum = rows => rows.reduce((total, row) => total + row.residual, 0);
const featureName = feature => 'AB'[feature];

function example() {
  const rows = Array.from({length:96}, (_, i) => {
    const a = i + 1;
    const b = i * 29 % 97 + 1;
    const target = state.sample === 'step'
      ? (a > 56 ? 4 : 0) + (b > 62 ? 1.8 : 0)
      : Math.sin(a / 13) * 2 + (b > 47 ? 1.6 : 0);
    const y = target + Math.sin(i * 2.4) * .32;
    return {x:[a,b], target:y, residual:y};
  });
  const mean = sum(rows) / rows.length;
  rows.forEach(row => row.residual -= mean);
  return rows;
}

function boundaries(rows, feature) {
  const sorted = rows.map(row => row.x[feature]).sort((a,b) => a-b);
  return Array.from({length:state.bins-1}, (_, i) =>
    sorted[Math.ceil((i+1)*sorted.length/state.bins)-1]);
}

function histogram(rows, feature, cuts) {
  const bins = Array.from({length:cuts.length+1}, () => ({count:0, residual:0}));
  for (const row of rows) {
    const index = cuts.findIndex(cut => row.x[feature] <= cut);
    const bin = bins[index < 0 ? cuts.length : index];
    bin.count++;
    bin.residual += row.residual;
  }
  return bins;
}

function scores(bins) {
  const count = bins.reduce((total, bin) => total+bin.count, 0);
  const residual = bins.reduce((total, bin) => total+bin.residual, 0);
  const value = (r,n) => r*r/(n+state.penalty);
  let left = 0, leftResidual = 0;
  return bins.slice(0,-1).map((bin,index) => {
    left += bin.count;
    leftResidual += bin.residual;
    const right = count-left;
    const gain = Math.min(left,right) < state.min ? null :
      value(leftResidual,left)+value(residual-leftResidual,right)-value(residual,count);
    return {index,left,right,gain};
  });
}

function bestSplit(rows, cuts) {
  let best = null;
  cuts.forEach((boundaries,feature) => {
    for (const score of scores(histogram(rows,feature,boundaries))) {
      if (score.gain > (best?.gain ?? 0)) {
        best = {...score,feature,threshold:boundaries[score.index]};
      }
    }
  });
  return best;
}

function partition(rows, split) {
  const left = [], right = [];
  for (const row of rows) {
    (row.x[split.feature] <= split.threshold ? left : right).push(row);
  }
  return [left,right];
}

function select(key,label,options) {
  return `<label>${label}<select data-key="${key}">${options.map(([value,text]) =>
    `<option value="${value}" ${String(value) === String(state[key]) ? 'selected' : ''}>${text}</option>`
  ).join('')}</select></label>`;
}

function slider(key,label,value,min,max) {
  return `<label><span class="range-head">${label}<output class="output">${value}</output></span>
    <input type="range" data-key="${key}" min="${min}" max="${max}" value="${value}"></label>`;
}

function toyControls() {
  return select('sample','Toy dataset',[['step','Step pattern'],['wave','Wave pattern']]) +
    slider('bins','Feature bins',state.bins,2,16) +
    slider('min','Minimum leaf rows',state.min,2,20) +
    slider('penalty','L2 penalty',state.penalty,1,20);
}

function chart(bins,label,cut=-1,scale=Math.max(...bins.map(bin=>bin.count),1),color='') {
  const bars = bins.map((bin,i) => {
    const side = cut < 0 ? '' : i <= cut ? 'left' : 'right';
    return `<i class="bin ${side}" title="Bin ${i+1}: ${bin.count} rows, residual sum ${bin.residual.toFixed(2)}"
      style="--height:${100*bin.count/scale}%"></i>`;
  });
  return `<div class="plot ${color}" style="--bins:${bins.length}" role="img"
    aria-label="${label}. Rows per bin: ${bins.map(bin=>bin.count).join(', ')}.">${bars.join('')}</div>
    <div class="axis"><span>Bin 1</span><span>Bin ${bins.length}</span></div>`;
}


function residualChart(bins, label, cut) {
  const max = Math.max(...bins.map(bin => Math.abs(bin.residual)), 1);
  const bars = bins.map((bin, i) => {
    const value = bin.residual;
    return `<div class="residual-bin" title="Bin ${i+1}: ${value.toFixed(2)}">
      <i class="bin ${i <= cut ? 'left' : 'right'} ${value < 0 ? 'negative' : 'positive'}"
        style="--height:${50 * Math.abs(value) / max}%"></i></div>`;
  });
  return `<div class="plot residual" style="--bins:${bins.length}" role="img"
    aria-label="${label}. Residual sums by bin: ${bins.map(bin=>bin.residual.toFixed(2)).join(', ')}.">${bars.join('')}</div>
    <div class="axis"><span>Bin 1</span><span>Center line = 0</span><span>Bin ${bins.length}</span></div>`;
}

function metric(label,value) {
  return `<div class="metric"><small>${label}</small><strong>${value}</strong></div>`;
}


function datasetView(rows) {
  const feature = state.feature;
  const values = rows.map(row=>row.target);
  const min = Math.min(...values);
  const max = Math.max(...values);
  const mean = values.reduce((total,value)=>total+value,0)/rows.length;
  const points = rows.map(row=>`<span class="observation"
    style="--x:${4+row.x[feature]/100*92}%;--y:${5+(row.target-min)/(max-min)*90}%"
    title="Feature ${featureName(feature)}: ${row.x[feature]}, target: ${row.target.toFixed(2)}"></span>`).join('');
  const tableRows = rows.map((row,index)=>`<tr><th scope="row">${index+1}</th><td>${row.x[0]}</td>
    <td>${row.x[1]}</td><td>${row.target.toFixed(2)}</td><td>${row.residual.toFixed(2)}</td></tr>`).join('');
  return [
    select('sample','Toy dataset',[['step','Step pattern'],['wave','Wave pattern']])+
    select('feature','Horizontal axis',[[0,'Feature A'],[1,'Feature B']])+
    '<p class="note">Your dataset and feature choices carry into Histogram Lab.</p>',
    `<h3>Target vs. feature ${featureName(feature)}</h3>
    <div class="scatter" role="img" aria-label="Scatter plot of target versus feature ${featureName(feature)} for ${rows.length} rows. The exact values are in the data table.">
      <div class="scatter-scale" aria-hidden="true"><span>${max.toFixed(1)}</span><span>${min.toFixed(1)}</span></div>
      <div class="scatter-plot">${points}</div></div>
    <div class="axis"><span>0</span><span>Feature ${featureName(feature)}</span><span>100</span></div>
    <div class="metrics">${metric('Rows',rows.length)}${metric('Input features',2)}${metric('Mean target',mean.toFixed(2))}</div>
    <p class="note">Each dot is a row. Its residual is the distance between its target and the mean target, with a sign.</p>
    <details class="data-details"><summary>View all ${rows.length} rows</summary>
      <div class="data-scroll" role="region" aria-label="Toy dataset rows" tabindex="0"><table>
        <thead><tr><th scope="col">Row</th><th scope="col">Feature A</th><th scope="col">Feature B</th><th scope="col">Target</th><th scope="col">Residual</th></tr></thead>
        <tbody>${tableRows}</tbody>
      </table></div>
    </details>
    <div class="actions"><a class="continue" href="#lab">Continue to Histogram Lab →</a></div>`
  ];
}


function gainChart(candidates, active) {
  const max = Math.max(...candidates.map(item=>Math.abs(item.gain ?? 0)),1);
  return `<div class="mini-heading"><h3>Gain by split cutoff</h3><span>Select a bar to move the split</span></div>
  <div class="gain-chart" style="--cuts:${candidates.length}">${candidates.map(item=>{
    const label = 'After bin '+(item.index+1)+': '+(item.gain?.toFixed(2) ?? 'ineligible');
    return `<button data-cut="${item.index}" aria-label="${label}" title="${label}" aria-pressed="${item.index===active}">
      <i style="--bar:${Math.abs(item.gain ?? 0)/max*42}%" class="${item.gain<0 ? 'negative' : 'positive'}"></i>
      <small>${item.index+1}</small></button>`;
  }).join('')}</div>`;
}

function predictionChart(rows, root) {
  function prediction(row) {
    let leaf = root;
    while (leaf.split) {
      const {feature,threshold} = leaf.split;
      leaf = leaf.children[row.x[feature]<=threshold ? 0 : 1];
    }
    return sum(leaf.rows)/(leaf.rows.length+state.penalty);
  }
  const range = Math.max(...rows.map(row=>Math.abs(row.residual)),1);
  const dots = rows.map(row=>{
    const predicted = prediction(row);
    const x = 4+row.x[0]*.92;
    const y = value => 50+value/range*43;
    return `<span class="observation actual" style="--x:${x}%;--y:${y(row.residual)}%"></span>
      <span class="observation predicted" style="--x:${x}%;--y:${y(predicted)}%"
        title="Feature A: ${row.x[0]}, correction: ${predicted.toFixed(2)}"></span>`;
  }).join('');
  return `<div class="mini-heading"><h3>Tree correction by row</h3><span><i class="legend actual"></i> Residual <i class="legend predicted"></i> Tree correction</span></div>
    <div class="scatter tree-plot"><div class="scatter-scale" aria-hidden="true"><span>+${range.toFixed(1)}</span><span>−${range.toFixed(1)}</span></div>
    <div class="scatter-plot" role="img" aria-label="Observed residuals and the current tree’s predictions, plotted against feature A">${dots}</div></div>
    <div class="axis"><span>0</span><span>Feature A</span><span>100</span></div>`;
}

function lab(rows,cuts) {
  const feature = state.feature;
  const bins = histogram(rows,feature,cuts[feature]);
  const candidates = scores(bins);
  const best = candidates.filter(item => item.gain !== null).sort((a,b)=>b.gain-a.gain)[0];
  const index = Math.min(state.cutoff ?? best?.index ?? 0,bins.length-2);
  const candidate = candidates[index];
  const controls = slider('cutoff','Split after bin',index+1,1,bins.length-1) +
    select('feature','Feature',[[0,'Feature A'],[1,'Feature B']]) +
    select('measure','Histogram values',[['residual','Residual sums'],['count','Row counts']]) +
    toyControls();
  return [controls,`<div class="mini-heading chart-heading"><h3>${state.measure === 'residual' ? 'Residual sum per bin' : 'Rows per bin'} · Feature ${featureName(feature)}</h3>
    <span><i class="legend predicted"></i> Left child <i class="legend actual"></i> Right child</span></div>
    ${state.measure === 'residual' ? residualChart(bins,'Feature histogram',index) : chart(bins,'Feature histogram',index)}
    <div class="metrics">${metric('Left child',candidate.left+' rows')}${metric('Right child',candidate.right+' rows')}
    ${metric('Split gain',candidate.gain?.toFixed(2) ?? 'Ineligible')}</div>
    <p class="note">Values at or below ${cuts[feature][index]} go left.
    ${best ? 'Best eligible cutoff for this feature: bin '+(best.index+1)+' (gain '+best.gain.toFixed(2)+').' :
      'No cutoff meets the minimum leaf size.'}
    A higher gain means a larger drop in the training objective.</p>${gainChart(candidates,index)}`];
}

function tree(rows,cuts) {
  const root = {rows,depth:0};
  const leaves = [root];
  let next;
  for (let step=0; step<=state.steps; step++) {
    next = leaves.filter(leaf=>leaf.depth<state.depth)
      .map(leaf=>({leaf,split:bestSplit(leaf.rows,cuts)}))
      .filter(candidate=>candidate.split)
      .sort((a,b)=>b.split.gain-a.split.gain)[0];
    if (!next || step===state.steps) break;
    const {leaf,split} = next;
    leaf.split = split;
    leaf.children = partition(leaf.rows,split).map(rows=>({rows,depth:leaf.depth+1}));
    leaves.splice(leaves.indexOf(leaf),1,...leaf.children);
  }
  function branch(node,direction='') {
    const title = node.split ? featureName(node.split.feature)+' ≤ '+node.split.threshold :
      'Leaf '+(sum(node.rows)/(node.rows.length+state.penalty)).toFixed(2);
    return `<li><div class="node ${node.split ? '' : 'leaf'}">
      ${direction ? `<small>${direction}</small>` : ''}<strong>${title}</strong>
      <small>${node.rows.length} rows${node.split ? ' · gain '+node.split.gain.toFixed(2) : ''}</small>
      </div>${node.children ? `<ol>${branch(node.children[0],'Left')}${branch(node.children[1],'Right')}</ol>` : ''}</li>`;
  }
  return [toyControls()+slider('depth','Maximum depth',state.depth,1,4),
    `<h3>Tree structure</h3><div class="tree-scroll"><ol class="tree-diagram">${branch(root)}</ol></div>
    <div class="actions"><button data-action="grow" ${next ? '' : 'disabled'}>Grow next split</button>
    <button data-action="reset" ${state.steps ? '' : 'disabled'}>Reset tree</button></div>
    <p class="note" style="margin-top:12px">${next ?
      'Next candidate: '+featureName(next.split.feature)+' ≤ '+next.split.threshold+' (gain '+next.split.gain.toFixed(2)+').' :
      'No split can improve the objective within these limits.'} Each leaf shows the correction before applying a learning rate.</p>${predictionChart(rows,root)}`];
}

function algorithm(rows,cuts) {
  const controls = toyControls()+select('method','Histogram builder',[
    ['rebuild','Rebuild both children'],['subtract','Build one + subtract']
  ]);
  const split = bestSplit(rows,cuts);
  if (!split) return [controls,'<p class="note">No eligible positive-gain split. Try reducing the minimum leaf size or changing the bin count.</p>'];
  const [small,large] = partition(rows,split).sort((a,b)=>a.length-b.length);
  const feature = 1-split.feature;
  const parentBins = histogram(rows,feature,cuts[feature]);
  const smallBins = histogram(small,feature,cuts[feature]);
  const subtract = state.method==='subtract';
  const largeBins = subtract ? parentBins.map((bin,i)=>({
    count:bin.count-smallBins[i].count,
    residual:bin.count===smallBins[i].count ? 0 : bin.residual-smallBins[i].residual
  })) : histogram(large,feature,cuts[feature]);
  const scale = Math.max(...parentBins.map(bin=>bin.count));
  const figure = (label,bins,color) =>
    `<figure><figcaption>${label}</figcaption>${chart(bins,label,-1,scale,color)}</figure>`;
  return [controls,`<h3>Histograms for feature ${featureName(feature)} · split on ${featureName(split.feature)} ≤ ${split.threshold}</h3>
    <div class="equation">${figure('Parent',parentBins,'')}<span class="operator">${subtract ? '−' : '='}</span>
    ${figure('Smaller child',smallBins,'chart-rust')}<span class="operator">${subtract ? '=' : '+'}</span>
    ${figure('Larger child',largeBins,'chart-green')}</div>
    <div class="metrics">${metric('Row updates · shown feature',subtract ? small.length : rows.length)}
    ${metric('Bin subtractions',subtract ? parentBins.length : 0)}${metric('Larger child',large.length+' rows')}</div>
    <p class="note">${subtract ?
      'Count the smaller child’s rows, then subtract its bins from the parent to get the larger child.' :
      'Count the rows in each child separately.'}
    Both children need histograms before the trainer can look for their next splits.</p><div class="mini-heading"><h3>Work per feature</h3><span>Operation counts</span></div>
${[['Rebuild both',rows.length,0],['Subtract',small.length,parentBins.length]].map(([label,updates,subtractions])=>`
  <div class="bench-row work-row ${label===(subtract ? 'Subtract' : 'Rebuild both') ? 'selected' : ''}">
    <span>${label}</span><div class="track" aria-hidden="true"><i style="width:${updates/rows.length*100}%"></i>
    <i class="subtraction" style="width:${subtractions/rows.length*100}%"></i></div>
    <strong title="Row updates + bin subtractions">${updates}${subtractions ? ' + '+subtractions : ''}</strong>
  </div>`).join('')}
<p class="note"><i class="legend predicted"></i> Row updates <i class="legend actual"></i> Bin subtractions. These counts describe different operations, so they don’t predict runtime.</p>`];
}

const median = values => [...values].sort((a,b)=>a-b)[Math.floor(values.length/2)];
const seconds = ms => (ms/1000).toFixed(3)+' s';
function speed() {
  const run = window.recordedRuns[state.dataset+'/'+state.seed];
  const threads = [1,2,4,8].filter(n=>run.models['subtract'+n]);
  if (!threads.includes(state.threads)) state.threads = 4;
  const base = median(run.models.rebuild1);
  const selected = run.models['subtract'+state.threads];
  const time = median(selected);
  const series = [['Rebuild · 1 thread',base,false],...threads.map(n=>
    ['Subtract · '+n+(n===1 ? ' thread' : ' threads'),median(run.models['subtract'+n]),n===state.threads])];
  const max = Math.max(...series.map(item=>item[1]));
  return [
    select('dataset','Dataset',[['bike','Bike Sharing'],['news','Online News'],['sgemm','SGEMM']])+
    select('seed','Split seed',[17,29,43].map(n=>[n,n]))+
    select('threads','Highlight threads',threads.map(n=>[n,n]))+
    '<p class="note">Only measured configurations appear for each split.</p>',
    `<h3>Median fit time · ${run.rows.toLocaleString('en-US')} training rows</h3>
    ${series.map(([name,ms,active])=>`<div class="bench-row ${active ? 'selected' : ''}"><span>${name}</span>
      <div class="track" aria-hidden="true"><i style="width:${ms/max*100}%"></i></div><strong>${seconds(ms)}</strong></div>`).join('')}
    <div class="metrics">${metric('Selected fit time',seconds(time))}${metric('Rebuild ÷ selected',(base/time).toFixed(2)+'×')}
    ${metric('Repeat range',seconds(Math.min(...selected))+' to '+seconds(Math.max(...selected)))}</div>
    <p class="note">Each bar is the median of three runs on the same machine. Compare the two one-thread bars to see what subtraction alone changed.</p>`
  ];
}

function render() {
  const hash = location.hash.slice(1);
  const view = Object.hasOwn(titles,hash) ? hash : 'dataset';
  const [title,description] = titles[view];
  document.querySelectorAll('.views a').forEach(link => {
    if (link.hash === '#'+view) link.setAttribute('aria-current','page');
    else link.removeAttribute('aria-current');
  });
  const focused = document.activeElement?.dataset;
  const rows = example();
  const cuts = [0,1].map(feature=>boundaries(rows,feature));
  const [controls,stage] = {dataset:datasetView,lab,tree,algorithm,speed}[view](rows,cuts);

  if (workspace.dataset.view !== view) {
    workspace.dataset.view = view;
    workspace.innerHTML = `<header class="view-head"><h2 id="view-title">${title}</h2><p>${description}</p></header>
      <div class="work-grid"><div class="controls"></div><div class="stage"></div></div>`;
  }
  const panel = workspace.querySelector('.controls');
  if (!panel.children.length || view==='speed') {
    panel.innerHTML = controls;
    if (focused?.key) panel.querySelector(`[data-key="${focused.key}"]`)?.focus();
  } else {
    // Keep range inputs mounted during a drag.
    const template = document.createElement('template');
    template.innerHTML = controls;
    template.content.querySelectorAll('input').forEach(next=>{
      const input = panel.querySelector(`[data-key="${next.dataset.key}"]`);
      input.max = next.max;
      input.value = next.value;
      input.closest('label').querySelector('output').value = next.value;
    });
  }
  workspace.querySelector('.stage').innerHTML = stage;
  if (focused?.action) {
    const button = workspace.querySelector(`[data-action="${focused.action}"]`);
    (button?.disabled ? workspace.querySelector('[data-action]:not(:disabled)') : button)?.focus();
  }
}

function change(event) {
  const {key} = event.target.dataset;
  if (!key) return;
  const {value} = event.target;
  state[key] = key==='cutoff' ? Number(value)-1 : typeof state[key]==='number' ? Number(value) : value;
  if (['sample','bins','min','penalty','feature'].includes(key)) state.cutoff = null;
  if (['sample','bins','min','penalty','depth'].includes(key)) state.steps = 0;
  render();
}
workspace.addEventListener('input',event=>{ if (event.target.type==='range') change(event); });
workspace.addEventListener('change',event=>{ if (event.target.tagName==='SELECT') change(event); });
workspace.addEventListener('click',event=>{
  const cutoff = event.target.closest('[data-cut]');
  if (cutoff) {
    state.cutoff = Number(cutoff.dataset.cut);
    render();
    workspace.querySelector('[data-cut="'+state.cutoff+'"]')?.focus();
    return;
  }
  const action = event.target.dataset.action;
  if (action) {
    state.steps = action==='grow' ? state.steps+1 : 0;
    render();
  }
});
window.addEventListener('hashchange',render);
render();





