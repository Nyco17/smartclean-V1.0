const input = document.querySelector('#photo');
const preview = document.querySelector('#preview');
const placeholder = document.querySelector('#placeholder');
const analyseButton = document.querySelector('#analyse-button');
const form = document.querySelector('#scan-form');
const resultBox = document.querySelector('#result');

const ADVICE = {
  plastique: "Déposez ce déchet dans la poubelle dédiée aux plastiques.",
  papier_carton: "Déposez ce déchet propre et sec dans la poubelle dédiée au papier et au carton.",
  verre: "Déposez ce déchet dans le bac à verre.",
  metal: "Déposez ce déchet dans la poubelle dédiée aux métaux.",
  organique: "Déposez ce déchet dans le bac organique ou dans un compost.",
  autres: "Renseignez-vous sur la filière locale pour ce type de déchet.",
};
// Ordre alphabétique = ordre des classes de image_dataset_from_directory
const FALLBACK_CLASSES = ["autres", "metal", "organique", "papier_carton", "plastique", "verre"];
const CONFIDENCE_THRESHOLD = 60;

let model = null;
let modelState = 'unknown'; // 'loading' | 'ready' | 'missing'
let classNames = FALLBACK_CLASSES;

function showError(message, detail) {
  resultBox.className = 'result error-result';
  resultBox.innerHTML =
    '<span class="result-kicker">Analyse impossible</span>' +
    `<h2>${message}</h2>` +
    (detail ? `<p>${detail}</p>` : '');
  resultBox.hidden = false;
}

function showResult(category, confidence) {
  const label = category.replace('_', ' / ').toUpperCase();
  const advice = ADVICE[category] || ADVICE.autres;
  resultBox.className = 'result';
  resultBox.innerHTML =
    '<div class="result-heading">' +
      '<span class="result-kicker">Catégorie détectée</span>' +
      `<strong>${label}</strong>` +
    '</div>' +
    `<div class="confidence-row"><span>Confiance</span><strong>${confidence} %</strong></div>` +
    `<div class="confidence-track"><span style="width: ${confidence}%"></span></div>` +
    `<p class="advice"><span>♻</span>${advice}</p>`;
  resultBox.hidden = false;
}

function loadScript(src) {
  return new Promise((resolve, reject) => {
    const s = document.createElement('script');
    s.src = src;
    s.onload = resolve;
    s.onerror = () => reject(new Error('Chargement TF.js impossible'));
    document.head.appendChild(s);
  });
}

async function ensureTFJS() {
  if (window.tf) return true;
  await loadScript('https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.22.0/dist/tf.min.js');
  return !!window.tf;
}

async function loadModel() {
  if (modelState === 'ready') return true;
  if (modelState === 'missing') return false;
  modelState = 'loading';
  try {
    const ok = await ensureTFJS();
    if (!ok) throw new Error('tf absent');
    const response = await fetch('model/model.json');
    if (!response.ok) throw new Error('model.json absent');
    model = await tf.loadGraphModel('model/model.json');
    try {
      const names = await (await fetch('model/class_names.json')).json();
      if (Array.isArray(names) && names.length) classNames = names;
    } catch (_) { /* noms par défaut */ }
    modelState = 'ready';
    return true;
  } catch (err) {
    console.error('SMARTCLEAN: chargement du modèle échoué', err);
    modelState = 'missing';
    return false;
  }
}

async function predict(file) {
  const img = await createImageBitmap(file);
  const probs = tf.tidy(() => {
    const pixels = tf.browser.fromPixels(img)
      .resizeBilinear([224, 224])
      .toFloat()
      .div(127.5)
      .sub(1)
      .expandDims(0);
    return model.predict(pixels);
  });
  const values = await probs.data();
  probs.dispose();
  img.close();
  let best = 0;
  for (let i = 1; i < values.length; i++) if (values[i] > values[best]) best = i;
  return { category: classNames[best], confidence: Math.round(values[best] * 1000) / 10 };
}

input.addEventListener('change', () => {
  const file = input.files[0];
  if (!file) return;

  if (!['image/jpeg', 'image/png', 'image/webp'].includes(file.type)) {
    alert('Veuillez choisir une image JPG, PNG ou WebP.');
    input.value = '';
    return;
  }

  if (file.size > 10 * 1024 * 1024) {
    alert("L'image est trop volumineuse. Taille maximale : 10 Mo.");
    input.value = '';
    return;
  }

  const reader = new FileReader();
  reader.onload = () => {
    preview.src = reader.result;
    preview.hidden = false;
    placeholder.hidden = true;
    analyseButton.disabled = false;
  };
  reader.readAsDataURL(file);
});

form.addEventListener('submit', async (event) => {
  event.preventDefault();
  const file = input.files[0];
  if (!file) {
    showError('Veuillez sélectionner une photographie.');
    return;
  }

  analyseButton.disabled = true;
  analyseButton.textContent = 'Analyse…';
  resultBox.hidden = true;

  const ready = await loadModel();
  if (!ready) {
    showError(
      "Le modèle n'est pas encore disponible.",
      "Le modèle de reconnaissance est en cours d'entraînement. Revenez bientôt !"
    );
    analyseButton.disabled = false;
    analyseButton.textContent = 'Analyser';
    return;
  }

  try {
    const { category, confidence } = await predict(file);
    if (confidence < CONFIDENCE_THRESHOLD) {
      showError(
        "Le modèle n'est pas suffisamment certain.",
        "Prenez une photo plus nette, rapprochée et avec un bon éclairage."
      );
    } else {
      showResult(category, confidence);
    }
  } catch (_) {
    showError("Cette image ne peut pas être analysée.");
  }
  analyseButton.disabled = false;
  analyseButton.textContent = 'Analyser';
});
