/** Tiny argv parser: --key value, --key=value, --flag, --no-flag. */
export function parseArgs(argv = process.argv.slice(2)) {
  const out = {};
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (!a.startsWith('--')) continue;
    let key = a.slice(2);
    if (key.includes('=')) {
      const [k, ...rest] = key.split('=');
      out[camel(k)] = rest.join('=');
    } else if (key.startsWith('no-')) {
      out[camel(key.slice(3))] = false;
    } else if (argv[i + 1] === undefined || argv[i + 1].startsWith('--')) {
      out[camel(key)] = true;
    } else {
      out[camel(key)] = argv[++i];
    }
  }
  return out;
}

const camel = (s) => s.replace(/-([a-z])/g, (_, c) => c.toUpperCase());
export const list = (v) => (typeof v === 'string' ? v.split(',').map((s) => s.trim()).filter(Boolean) : undefined);
