// The lesson. One entry per step: `t` title, `s` sentence, `pic` drawing, `slide` slider label, `v` slider start.
// `algos` are only shown on demand. The first one is Robothoven's choice.
const AX = 'https://arxiv.org/abs/', FR = 'https://fr.wikipedia.org/wiki/', EN = 'https://en.wikipedia.org/wiki/';
const NORM = ['Wikipédia (en anglais)', EN + 'Normalization_(machine_learning)'], ATT = ['Wikipédia', FR + 'Attention_(apprentissage_automatique)'], GRAD = ['Wikipédia (en anglais)', EN + 'Stochastic_gradient_descent'], TR = ['Wikipédia (en anglais)', EN + 'Transformer_(deep_learning)'];
const STEPS = [
  { c: '#cfc6b2', t: 'Changer la note en nombres', s: 'Une machine ne sait que calculer. Chaque note devient donc une liste de nombres.', tech: 'embedding', pic: 'nombres', slide: 'Note', v: .5,
    algos: [{ n: 'Embedding', idea: 'Une liste de nombres par note, apprise pendant l\'entraînement. Robothoven utilise 256 nombres.', good: 'Les notes qui se ressemblent finissent proches.', bad: 'Au départ, les listes ne veulent rien dire.', links: [['Wikipédia', FR + 'Word_embedding']] }] },
  { c: '#e3bf62', t: 'Écouter les notes d\'avant', s: 'Pour deviner la suite, chaque note regarde les précédentes et choisit lesquelles comptent.', tech: 'attention', pic: 'ecouter', slide: 'Note', v: .8,
    algos: [{ n: 'Multi-têtes', idea: 'Plusieurs oreilles écoutent en même temps, et chacune peut suivre autre chose.', good: 'Entend tout le passé.', bad: 'Long à calculer quand le morceau s\'allonge.', links: [['Article de 2017', AX + '1706.03762'], ATT] },
      { n: 'Fenêtre glissante', kind: 'fenetre', idea: 'N\'écouter que les dernières notes.', good: 'Rapide, même sur un long morceau.', bad: 'Oublie le thème du début.', links: [['Article de 2020', AX + '2004.05150'], ATT] },
      { n: 'GQA', kind: 'gqa', idea: 'Les oreilles se partagent les mêmes fiches sur les notes passées.', good: 'Prend moins de mémoire.', bad: 'Un tout petit peu moins précis.', links: [['Article de 2023', AX + '2305.13245'], TR] }] },
  { c: '#8fb8d4', t: 'Savoir dans quel ordre', s: 'L\'écoute seule ne dit pas qui vient avant qui. On ajoute donc à chaque note sa place.', tech: 'position', pic: 'ordre', slide: 'Déplacer', v: 0,
    algos: [{ n: 'RoPE', idea: 'Chaque note tourne comme une aiguille. L\'angle entre deux aiguilles donne leur distance.', good: 'Un motif se reconnaît partout dans le morceau.', bad: 'Moins fiable sur des morceaux plus longs que ceux appris.', links: [['Article de 2021', AX + '2104.09864'], TR] },
      { n: 'Position apprise', kind: 'apprise', idea: 'Un badge pour chaque place, appris par cœur.', good: 'Très simple.', bad: 'Perdue au-delà de la dernière place apprise.', links: [['Article de 2017', AX + '1706.03762'], TR] },
      { n: 'ALiBi', kind: 'alibi', idea: 'Plus une note est loin, moins on l\'entend.', good: 'Rien à apprendre.', bad: 'Un vieux thème devient difficile à retrouver.', links: [['Article de 2021', AX + '2108.12409'], TR] }] },
  { c: '#dd8f7c', t: 'Régler le volume', s: 'À force de calculs, les nombres deviennent énormes ou minuscules. On les remet à la bonne taille avant chaque calcul.', tech: 'normalisation', pic: 'volume', slide: 'Volume', v: .9,
    algos: [{ n: 'RMSNorm', idea: 'Ramener les nombres à une taille fixe.', good: 'Simple et rapide.', bad: 'Ne rend pas la machine plus intelligente, seulement plus stable.', links: [['Article de 2019', AX + '1910.07467'], NORM] },
      { n: 'LayerNorm', kind: 'layernorm', idea: 'Recentrer les nombres autour de zéro, puis les ramener à une taille fixe.', good: 'Très stable.', bad: 'Un calcul de plus, pour presque le même résultat.', links: [['Article de 2016', AX + '1607.06450'], NORM] },
      { n: 'QK-norm', kind: 'qknorm', idea: 'Régler aussi le volume à l\'intérieur de l\'écoute. Robothoven l\'utilise en plus de RMSNorm.', good: 'L\'écoute ne se bloque pas sur une seule note.', bad: 'Une note ne peut plus insister en criant plus fort.', links: [['Article de 2020', AX + '2010.04245'], NORM] }] },
  { c: '#dba6ba', t: 'Réfléchir', s: 'Après avoir écouté, chaque note fait son propre calcul. Des portes laissent passer certains nombres et en bloquent d\'autres.', tech: 'réseau de neurones', pic: 'reflechir', slide: 'Changer', v: .3,
    algos: [{ n: 'SwiGLU', idea: 'Un calcul donne le nombre, un autre décide si la porte s\'ouvre.', good: 'Plus souple.', bad: 'Un calcul de plus à faire.', links: [['Article de 2020', AX + '2002.05202'], ['Wikipédia (en anglais)', EN + 'Swish_function']] },
      { n: 'GELU', kind: 'gelu', idea: 'Une règle unique décide de ce qui passe.', good: 'Plus simple.', bad: 'Un peu moins précis sur les grands modèles.', links: [['Article de 2016', AX + '1606.08415'], ['Wikipédia (en anglais)', EN + 'Activation_function']] },
      { n: 'Experts', kind: 'experts', idea: 'Beaucoup de spécialistes, mais seuls quelques-uns travaillent à chaque note.', good: 'Une grande machine pour peu de calcul.', bad: 'Il faut garder tous les spécialistes en mémoire.', links: [['Article de 2017', AX + '1701.06538'], ['Wikipédia', FR + 'M%C3%A9lange_d%27experts']] }] },
  { c: '#b0a4d6', t: 'Recommencer 8 fois', s: 'Écouter, puis réfléchir : c\'est une couche. Robothoven en empile 8, et chacune ajoute sa retouche.', tech: 'couches', pic: 'recommencer', slide: 'Couches', v: .45,
    algos: [{ n: 'Avec route directe', idea: 'Chaque couche ajoute sa retouche à la note, sans la remplacer.', good: 'On peut empiler beaucoup de couches.', bad: 'Toutes les couches écrivent au même endroit.', links: [['Article de 2015', AX + '1512.03385'], ['Wikipédia', FR + 'R%C3%A9seau_neuronal_r%C3%A9siduel']] },
      { n: 'Sans route directe', kind: 'sans', idea: 'Chaque couche remplace tout par sa propre version.', good: 'Aide à comprendre à quoi sert la route.', bad: 'Le message se perd en chemin.', links: [['Article de 2015', AX + '1512.03385']] }] },
  { c: '#8fc2a2', t: 'Choisir la note', s: 'La machine donne une chance à chaque note, puis tire au sort. Le réglage « Audace » du Compositeur, c\'est ça.', tech: 'température', pic: 'choisir', slide: 'Audace', v: .4, draw: true,
    algos: [{ n: 'Température', idea: 'Creuser ou aplatir les écarts entre les notes.', good: 'Un seul bouton, qu\'on sent tout de suite.', bad: 'Trop bas, elle se répète. Trop haut, elle joue faux.', links: [['Wikipédia', FR + 'Fonction_softmax']] },
      { n: 'Top-p', kind: 'topp', slide: 'Garder', idea: 'Jeter les notes trop improbables avant le tirage. Robothoven combine les deux.', good: 'Évite les notes absurdes.', bad: 'Peut aussi écarter une belle surprise.', links: [['Article de 2019', AX + '1904.09751'], ['Wikipédia (en anglais)', EN + 'Top-p_sampling']] }] },
  { c: '#dfa56b', t: 'Apprendre de ses erreurs', s: 'Au début, elle joue au hasard. On lui montre de vrais morceaux, elle devine, on corrige. Des milliers de fois.', tech: 'entraînement', pic: 'apprendre', slide: 'Essais', v: .1,
    algos: [{ n: 'AdamW', kind: 'adamw', idea: 'Chaque réglage reçoit une correction à sa mesure.', good: 'Marche presque toujours.', bad: 'Demande plus de mémoire.', links: [['Article de 2017', AX + '1711.05101'], GRAD] },
      { n: 'SGD', kind: 'sgd', idea: 'La même règle pour tous les réglages.', good: 'Le plus simple.', bad: 'Lent pour ce genre de machine.', links: [['Wikipédia', FR + 'Algorithme_du_gradient_stochastique']] },
      { n: 'Muon', kind: 'muon', idea: 'Regarder tous les réglages ensemble, et avancer autant dans chaque direction.', good: 'Apprend souvent plus vite.', bad: 'Plus compliqué, et ne convient pas à tous les réglages.', links: [['Article de 2025', AX + '2502.16982'], GRAD] }] },
];
{
  const $ = i => document.getElementById(i), LAST = STEPS.length + 1;
  let at = 0, algo = null, v = 0;
  const play = tune => { const A = play.a ||= new AudioContext(); A.resume(); play.g?.gain.setTargetAtTime(0, A.currentTime, .03); const m = play.g = A.createGain(); m.gain.value = .5; m.connect(A.destination);
    tune.forEach((p, i) => [[1, .5], [2, .18], [3, .07]].forEach(([k, g]) => { const t = A.currentTime + .08 + i * .36, o = A.createOscillator(), e = A.createGain(); o.frequency.value = 440 * 2 ** ((p - 69) / 12) * k; e.gain.setValueAtTime(0, t); e.gain.linearRampToValueAtTime(g, t + .008); e.gain.exponentialRampToValueAtTime(.001, t + 1.2 / k); o.connect(e).connect(m); o.start(t); o.stop(t + 1.3); })); };
  const frame = (label, extra = '') => `<div class="pic"><svg id="svg" viewBox="0 0 360 200" aria-hidden="true"></svg><p id="say" aria-live="polite"></p>${label ? `<label>${label}<input type="range" id="slide" min="0" max="1" step=".01" value="${v}"></label>` : ''}${extra}</div>`;
  function paint(name) { const [svg, say] = PIC[name](v, algo?.kind); $('svg').innerHTML = svg; $('say').textContent = say; const b = $('slide')?.parentNode; if (b) { b.hidden = name === 'apprendre' && !!algo; b.firstChild.textContent = algo?.slide || STEPS[at - 1].slide; } }
  function card(s) {
    const a = algo || s.algos[0];
    $('algo').innerHTML = (s.algos.length > 1 ? `<div class="opts">${s.algos.map((x, i) => `<button id="a-${i}" data-a="${i}" aria-pressed="${x === a}">${x.n}</button>`).join('')}</div>` : '') + `<h2>${a.n}</h2><p>${a.idea}</p><ul class="pros"><li>${a.good}</li><li class="no">${a.bad}</li></ul><div class="links">${a.links.map(([t, u]) => `<a href="${u}">${t}</a>`).join('')}</div>`;
  }
  function draw() {
    document.documentElement.scrollTop = 0; algo = null;
    $('map').innerHTML = STEPS.map((s, i) => `<button id="m-${i + 1}" data-go="${i + 1}" style="--c:${s.c}" class="${i + 1 <= at ? 'done' : ''}" aria-label="Étape ${i + 1} : ${s.t}" ${i + 1 === at ? 'aria-current="step"' : ''}><i></i></button>`).join('');
    $('back').hidden = !at; $('next').textContent = !at ? 'Commencer' : at === LAST ? 'Écouter Robothoven' : at === LAST - 1 ? 'Voir la machine entière' : 'Suivant';
    const m = $('screen');
    if (!at) { m.innerHTML = `<div class="step"><div><h1>Comment une IA écrit de la musique ?</h1><p>Elle devine la note suivante. Puis elle recommence.</p><p>Suis une note dans la machine, en 8 petites étapes.</p></div>${frame('', '<button id="hear">Écouter</button>').replace('class="pic"', 'class="pic" style="--c:#e3bf62"')}</div><p class="foot"><a href="/confidentialite">Confidentialité</a></p>`; paint('intro'); return; }
    if (at === LAST) {
      const b = (i, t, n) => `<a href="#etape-${i}" style="--c:${STEPS[i - 1].c}"><b>${t}</b><span>${n}</span></a>`;
      m.innerHTML = `<div class="step"><div><h1>Voilà toute la machine</h1><p>Cet assemblage s'appelle un Transformer. C'est l'architecture de Robothoven : la note entre en haut, la suivante sort en bas.</p><p>Changer un bloc, c'est changer d'algorithme. La machine reste la même.</p></div><div class="stack">${b(1, 'Nombres', 'Embedding')}<div class="loop"><b>8 fois de suite</b>${b(4, 'Volume', 'RMSNorm')}${b(2, 'Écouter', 'Multi-têtes, QK-norm')}${b(3, 'Ordre, pendant l\'écoute', 'RoPE')}${b(4, 'Volume', 'RMSNorm')}${b(5, 'Réfléchir', 'SwiGLU')}</div>${b(4, 'Volume', 'RMSNorm')}${b(7, 'Choisir', 'Température, top-p')}</div></div>`; return;
    }
    const s = STEPS[at - 1]; v = s.v;
    m.innerHTML = `<div class="step"><div><h1>${s.t}</h1><p>${s.s}</p><p class="tech">Le mot technique : ${s.tech}</p></div>${frame(s.slide, s.draw ? '<button id="draw">Tirer une note</button>' : '').replace('class="pic"', `class="pic" style="--c:${s.c}"`)}</div><details id="more"><summary>${s.algos.length > 1 ? 'Voir les algorithmes possibles' : 'En savoir plus'}</summary><div id="algo"></div></details>`;
    paint(s.pic); card(s);
    $('more').addEventListener('toggle', () => { algo = $('more').open ? s.algos[0] : null; paint(s.pic); card(s); });
  }
  const go = n => { location.hash = n ? n === LAST ? 'machine' : 'etape-' + n : 'debut'; };
  const route = () => { const h = location.hash.slice(1), n = +h.replace('etape-', ''); at = h === 'machine' ? LAST : n > 0 && n < LAST ? n : 0; draw(); };
  document.addEventListener('click', e => {
    const t = e.target.closest('button'); if (!t) return; const s = STEPS[at - 1];
    if (t.id === 'next') at === LAST ? location.href = '/compositeur' : go(at + 1);
    else if (t.id === 'back') go(at - 1);
    else if (t.dataset.go) go(+t.dataset.go);
    else if (t.id === 'hear') play(TUNE);
    else if (t.dataset.a) { algo = s.algos[+t.dataset.a]; card(s); paint(s.pic); $(t.id).focus({ preventScroll: true }); }
    else if (t.id === 'draw') { let r = Math.random() * PIC.p.reduce((a, b) => a + b), i = 0; while (i < 6 && (r -= PIC.p[i]) > 0) i++; if (!PIC.p[i]) i = 0; play([...TUNE, [60, 62, 64, 65, 67, 69, 71][i]]); $('say').textContent = `Elle a tiré ${['do', 'ré', 'mi', 'fa', 'sol', 'la', 'si'][i]}.${i ? '' : ' Comme Beethoven.'}`; }
  });
  document.addEventListener('input', e => { if (e.target.id === 'slide') { v = +e.target.value; paint(STEPS[at - 1].pic); } });
  // The previous version kept a list of experiments here. This one stores nothing, so clear it.
  try { localStorage.removeItem('robothoven-esquisses'); } catch {}
  addEventListener('hashchange', route); route();
}
