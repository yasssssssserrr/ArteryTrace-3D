import { Niivue } from '@niivue/niivue';

const byId = id => document.getElementById(id);
const modality = byId('modality');
const scan = byId('case');
const source = byId('source');
const plane = byId('plane');
const opacity = byId('opacity');
const render = byId('render');
const slices = byId('slices');
const reset = byId('reset');
const viewport = byId('viewport');
const message = byId('viewport-message');
const controls = [modality, scan, source, render, slices, plane, opacity];

const nv = new Niivue({
  backColor: [0, 0, 0, 1],
  show3Dcrosshair: false,
  isOrientCube: true,
  isColorbar: false,
  multiplanarShowRender: 'never',
  viewModeHotKey: '',
});
const sliceTypes = {
  all: nv.sliceTypeMultiplanar,
  axial: nv.sliceTypeAxial,
  coronal: nv.sliceTypeCoronal,
  sagittal: nv.sliceTypeSagittal,
};
const labelSources = {
  reference: 'Reference annotation',
  container: 'Submitted container',
  prediction: 'CoordMedNeXt baseline',
  balanced: 'CoordMedNeXt class balanced',
  resenc: 'nnU-Net ResEnc M',
};
const modalities = { ct: 'CTA', mr: 'MRA' };
const tracks = {
  ta36: { name: 'TopBrain TA36', labels: 36, intro: 'Explore 36 artery labels on CTA and MRA scans.' },
  tb56: {
    name: 'TopBrain TB56',
    labels: 56,
    intro: 'Explore 36 artery labels on CTA and MRA scans, plus veins on CTA and external carotids on MRA.',
  },
};
const splits = { validation: 'Validation', train: 'Training' };

let cases = [];
let track = tracks.ta36;
let view = 'render';
let loading = false;
let ready = false;

function selectScans(preferredId) {
  const available = cases.filter(item => modality.value === 'all' || item.modality === modality.value);
  scan.replaceChildren();
  for (const [split, label] of Object.entries(splits)) {
    const group = document.createElement('optgroup');
    group.label = label;
    for (const item of available.filter(item => item.split === split)) {
      group.append(new Option(`${modalities[item.modality]} · ${item.id.split('_').at(-1)}`, item.id));
    }
    if (group.children.length) scan.append(group);
  }

  const patient = preferredId?.split('_').at(-1);
  const preferred = available.find(item => item.id === preferredId)
    ?? available.find(item => item.id.split('_').at(-1) === patient);
  if (preferred) scan.value = preferred.id;
  byId('case-count').textContent = `${available.length} scans`;
  updateSources();
}

function updateSources() {
  const entry = cases.find(item => item.id === scan.value);
  const previous = source.value;
  const available = Object.entries(labelSources).filter(([key]) => key === 'reference' || entry?.[key]);
  source.replaceChildren(...available.map(([key, label]) => new Option(label, key)));
  if (available.some(([key]) => key === previous)) source.value = previous;
  byId('source-note').textContent = available.length === 1 ? 'No model prediction for this scan.' : '';
}

function showMessage(text, error = false) {
  message.textContent = text;
  message.hidden = !text;
  message.dataset.error = String(error);
}

function setViewControls() {
  const is3D = view === 'render';
  render.setAttribute('aria-pressed', String(is3D));
  slices.setAttribute('aria-pressed', String(!is3D));
  byId('slice-controls').hidden = is3D;
  byId('view-title').textContent = is3D ? '3D vessel map' : 'Scan and vessel labels';
  byId('view-hint').textContent = is3D
    ? 'Drag to rotate. Scroll to zoom.'
    : 'Click to move the crosshair. Scroll to browse slices.';
}

async function load() {
  if (loading) return;
  const entry = cases.find(item => item.id === scan.value);
  if (!entry) {
    ready = false;
    for (const control of [...controls, reset]) control.disabled = control !== modality;
    viewport.setAttribute('aria-busy', 'false');
    byId('case-meta').textContent = 'No scan selected';
    byId('status').textContent = '';
    showMessage('No scans match this modality.');
    return;
  }

  const focused = document.activeElement;
  loading = true;
  ready = false;
  for (const control of [...controls, reset]) control.disabled = true;
  viewport.setAttribute('aria-busy', 'true');
  showMessage('Loading scan…');
  byId('status').textContent = '';
  byId('case-meta').textContent = `${entry.id} · ${modalities[entry.modality]} · ${splits[entry.split]}`;
  setViewControls();

  const is3D = view === 'render';
  const labels = {
    url: `/api/${source.value}/${entry.id}.nii.gz`,
    colormap: 'random',
    cal_min: 0,
    cal_max: track.labels,
    opacity: is3D ? 1 : Number(opacity.value) / 100,
  };
  const volumes = is3D ? [labels] : [
    { url: `/api/image/${entry.id}.nii.gz`, colormap: 'gray' },
    labels,
  ];

  try {
    await nv.loadVolumes(volumes);
    if (nv.volumes.length !== volumes.length) throw new Error('Some scan files could not be opened.');
    nv.setInterpolation(true);
    nv.setSliceType(is3D ? nv.sliceTypeRender : sliceTypes[plane.value]);
    ready = true;
    showMessage('');
    byId('status').textContent = labelSources[source.value];
  } catch (error) {
    showMessage(`Unable to load this scan. ${error.message}`, true);
    byId('status').textContent = 'Choose a scan or select Retry load.';
  } finally {
    viewport.setAttribute('aria-busy', 'false');
    loading = false;
    for (const control of controls) control.disabled = false;
    plane.disabled = !ready;
    opacity.disabled = !ready;
    reset.disabled = false;
    reset.textContent = ready ? 'Reset view' : 'Retry load';
    if (document.activeElement === document.body && controls.includes(focused)) focused.focus();
  }
}

modality.addEventListener('change', () => {
  selectScans(scan.value);
  load();
});
scan.addEventListener('change', () => {
  updateSources();
  load();
});
source.addEventListener('change', load);
for (const [button, selectedView] of [[render, 'render'], [slices, 'slices']]) {
  button.addEventListener('click', () => {
    if (ready && view === selectedView) return;
    view = selectedView;
    load();
  });
}

plane.addEventListener('change', () => nv.setSliceType(sliceTypes[plane.value]));
opacity.addEventListener('input', () => {
  byId('opacity-value').value = `${opacity.value}%`;
});
opacity.addEventListener('change', () => nv.setOpacity(1, Number(opacity.value) / 100));
reset.addEventListener('click', () => {
  if (!ready) {
    load();
    return;
  }
  nv.scene.crosshairPos = [0.5, 0.5, 0.5];
  nv.setPan2Dxyzmm([0, 0, 0, 1]);
  nv.setRenderAzimuthElevation(110, 10);
  nv.setScale(1);
});

try {
  await nv.attachTo('gl');
  const response = await fetch('/api/cases', { cache: 'no-store' });
  if (!response.ok) throw new Error('Could not read the Fold 0 manifest. Run ta36 prepare first.');
  const dataset = await response.json();
  cases = dataset.cases;
  track = tracks[dataset.track];
  byId('track-name').textContent = track.name;
  byId('track-intro').textContent = track.intro;
  if (!cases.length) throw new Error('The Fold 0 manifest contains no scans.');
  selectScans();
  await load();
} catch (error) {
  viewport.setAttribute('aria-busy', 'false');
  byId('case-meta').textContent = 'Viewer unavailable';
  showMessage(`Viewer could not start. ${error.message}`, true);
}
