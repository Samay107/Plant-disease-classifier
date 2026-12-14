const form = document.querySelector('#upload-form');
const input = document.querySelector('#image-input');
const zone = document.querySelector('#dropzone');
const preview = document.querySelector('#preview');
const placeholder = document.querySelector('#placeholder');
const filename = document.querySelector('#filename');
const clear = document.querySelector('#clear');
const button = document.querySelector('#analyze');
const status = document.querySelector('#status');
const results = document.querySelector('#results');
const empty = document.querySelector('#empty-result');
const topLabel = document.querySelector('#top-label');
let selectedFile = null;
let previewUrl = null;
let revision = 0;
let controller = null;

function selectFile(file) {
  revision += 1;
  if (controller) controller.abort();
  selectedFile = null;
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = null;
  preview.hidden = true;
  preview.removeAttribute('src');
  placeholder.hidden = false;
  results.replaceChildren();
  results.hidden = true;
  empty.hidden = false;
  topLabel.hidden = true;
  clear.hidden = true;
  status.textContent = '';
  filename.textContent = 'JPEG, PNG or WebP · up to 10 MB';
  button.disabled = true;
  button.textContent = 'Analyze photograph ↗';
  if (!file) return;
  if (!['image/jpeg', 'image/png', 'image/webp'].includes(file.type)) {
    status.textContent = 'Choose a JPEG, PNG or WebP image.';
    return;
  }
  if (file.size > 10 * 1024 * 1024) {
    status.textContent = 'Choose an image smaller than 10 MB.';
    return;
  }
  selectedFile = file;
  previewUrl = URL.createObjectURL(file);
  preview.src = previewUrl;
  preview.hidden = false;
  placeholder.hidden = true;
  filename.textContent = file.name;
  clear.hidden = false;
  button.disabled = false;
}

input.addEventListener('change', () => selectFile(input.files[0]));
clear.addEventListener('click', () => { input.value = ''; selectFile(null); });
zone.addEventListener('dragover', event => { event.preventDefault(); zone.classList.add('dragging'); });
zone.addEventListener('dragleave', () => zone.classList.remove('dragging'));
zone.addEventListener('drop', event => {
  event.preventDefault();
  zone.classList.remove('dragging');
  input.value = '';
  selectFile(event.dataTransfer.files[0]);
});

form.addEventListener('submit', async event => {
  event.preventDefault();
  if (!selectedFile) return;
  const requestRevision = revision;
  controller = new AbortController();
  button.disabled = true;
  button.textContent = 'Analyzing…';
  status.textContent = 'Running the model on your photograph…';
  const data = new FormData();
  results.replaceChildren();
  results.hidden = true;
  empty.hidden = false;
  topLabel.hidden = true;
  data.append('image', selectedFile);
  try {
    const response = await fetch('/predict', {method:'POST', body:data, signal:controller.signal});
    const payload = await response.json();
    if (requestRevision !== revision) return;
    if (!response.ok) throw new Error(payload.error || 'Prediction failed. Please try again.');
    results.replaceChildren();
    const leafStatus = document.createElement('p');
    leafStatus.textContent = `Leaf score: ${(payload.leaf.score * 100).toFixed(1)}%`;
    results.append(leafStatus);
    if (!payload.leaf.detected) {
      const message = document.createElement('p');
      message.textContent = payload.message;
      results.append(message);
      results.hidden = false;
      empty.hidden = true;
      status.textContent = 'Leaf check did not pass. Disease classification was skipped.';
      return;
    }
    topLabel.hidden = false;
    for (const prediction of payload.predictions) {
      const card = document.createElement('div');
      card.className = 'prediction';
      const title = document.createElement('div');
      title.className = 'prediction-title';
      const plant = document.createElement('span');
      plant.className = 'plant';
      plant.textContent = prediction.plant;
      const score = document.createElement('span');
      score.className = 'score';
      score.textContent = (prediction.score * 100).toFixed(1) + '%';
      title.append(plant, score);
      const condition = document.createElement('p');
      condition.className = 'condition';
      condition.textContent = prediction.condition;
      const track = document.createElement('div');
      track.className = 'track';
      const fill = document.createElement('div');
      fill.className = 'fill';
      fill.style.width = (prediction.score * 100) + '%';
      track.append(fill);
      card.append(title, condition, track);
      results.append(card);
    }
    results.hidden = false;
    empty.hidden = true;
    status.textContent = 'Analysis complete. Percentages are model scores.';
  } catch (error) {
    if (error.name !== 'AbortError' && requestRevision === revision) {
      status.textContent = error.message || 'Could not connect. Check that the local server is running.';
    }
  } finally {
    if (requestRevision === revision) {
      button.disabled = !selectedFile;
      button.textContent = 'Analyze photograph ↗';
    }
  }
});
