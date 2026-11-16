const form = document.getElementById('upload');
const input = document.getElementById('file');
const bar = document.getElementById('upload-bar');
const errorBox = document.getElementById('upload-error');

function showError(message) {
  errorBox.textContent = message;
  errorBox.hidden = false;
  form.classList.remove('is-uploading');
  bar.style.width = '0';
}

function upload(file) {
  errorBox.hidden = true;
  form.classList.add('is-uploading');
  const body = new FormData();
  body.append('video', file);
  const xhr = new XMLHttpRequest();
  xhr.open('POST', '/api/drives');
  xhr.responseType = 'json';
  xhr.upload.onprogress = (e) => {
    if (e.lengthComputable) bar.style.width = `${(e.loaded / e.total) * 100}%`;
  };
  xhr.onload = () => {
    if (xhr.status === 202) location.href = `/drive/${xhr.response.id}`;
    else showError(xhr.response?.error ?? 'The upload was rejected. Check the file and try again.');
  };
  xhr.onerror = () => showError('The upload did not reach the app. Check that it is still running.');
  xhr.send(body);
}

if (!input.disabled) {
  input.addEventListener('change', () => input.files[0] && upload(input.files[0]));
  for (const type of ['dragover', 'dragleave', 'drop']) {
    form.addEventListener(type, (e) => {
      e.preventDefault();
      form.classList.toggle('is-over', type === 'dragover');
      if (type === 'drop' && e.dataTransfer.files[0]) upload(e.dataTransfer.files[0]);
    });
  }
}
