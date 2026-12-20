const input = document.querySelector('#photo');
const preview = document.querySelector('#preview');
const placeholder = document.querySelector('#placeholder');
const analyseButton = document.querySelector('#analyse-button');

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

document.querySelector('#scan-form').addEventListener('submit', () => {
  analyseButton.disabled = true;
  analyseButton.textContent = 'Analyse…';
});
