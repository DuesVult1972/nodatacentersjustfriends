// Several models at once (11-27, checklist "Model diversity"). The first model is 'default':
// its files come from FILES_ORIGIN and its crews are net, net-2, ... Every other model is listed
// in MODELS (JSON): {"Qwen3-1.7B": {"origin": "https://...", "label": "Qwen3 1.7B"}}, keyed by
// the model's name on its files origin (shard_model); its crews are m_<name>, m_<name>-2, ...
export function models(env) {
  let extra = {};
  try { extra = env.MODELS ? (typeof env.MODELS === 'string' ? JSON.parse(env.MODELS) : env.MODELS) : {}; } catch (e) { extra = {}; }
  const out = { default: { origin: env.FILES_ORIGIN || '', label: env.MODEL_LABEL || 'Main model' } };
  for (const [k, v] of Object.entries(extra || {})) if (/^[A-Za-z0-9._-]{1,80}$/.test(k) && v && v.origin) out[k] = { origin: v.origin, label: v.label || k };
  return out;
}
export const modelKey = (env, m) => (m && m !== 'default' && models(env)[m] ? m : 'default');
export const originFor = (env, m) => models(env)[modelKey(env, m)].origin;
export function crewSlug(m) {
  if (!m || m === 'default') return 'net';
  return 'm_' + String(m).toLowerCase().replace(/[^a-z0-9]+/g, '_').replace(/^_+|_+$/g, '').slice(0, 28);
}
export const CREW_ID = /^[a-z][a-z0-9_]{0,31}(-\d{1,6})?$/;
