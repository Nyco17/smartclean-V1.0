const input = document.querySelector('#photo');
const zone = document.querySelector('.scan-zone');

input.addEventListener('change', (event) => {
  const file = event.target.files[0];
  if (!file) return;

  if (!['image/jpeg', 'image/png', 'image/webp'].includes(file.type)) {
    alert('Veuillez choisir une image JPG, PNG ou WebP.');
    input.value = '';
    return;
  }

  if (file.size > 10 * 1024 * 1024) {
    alert("L'image dépasse la taille maximale de 10 Mo.");
    input.value = '';
    return;
  }

  const reader = new FileReader();
  reader.onload = () => {
    zone.innerHTML = `<img src="${reader.result}" alt="Image sélectionnée" style="width:100%;height:100%;object-fit:cover;border-radius:16px">`;
    document.querySelector('#result-label').textContent = 'Photo prête';
    document.querySelector('#category').textContent = 'En attente du modèle';
    document.querySelector('#category-tag').textContent = 'À ANALYSER';
    document.querySelector('#advice').textContent = 'La photographie a été chargée. Aucun modèle entraîné n’est encore intégré.';
  };
  reader.readAsDataURL(file);
});
