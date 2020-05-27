// Generates two synthetic demo datasets (with missing values + categorical columns + an id column).
// Run: npm run sample-data
import fs from 'node:fs/promises';
import { createRng, randn } from '../src/utils/random.js';

const rng = createRng(7);
const choice = (arr) => arr[Math.floor(rng() * arr.length)];
const maybeMissing = (v, p = 0.04) => (rng() < p ? '' : v);

await fs.mkdir('data/sample', { recursive: true });

// ---- classification: customer churn ----
{
  const lines = ['id,age,monthly_spend,tenure_months,support_calls,plan,city,churned'];
  for (let i = 1; i <= 600; i++) {
    const age = Math.round(Math.min(75, Math.max(18, 40 + randn(rng) * 12)));
    const plan = choice(['basic', 'standard', 'premium']);
    const city = choice(['Lahore', 'Karachi', 'Islamabad', 'Multan']);
    const tenure = Math.round(Math.max(1, 24 + randn(rng) * 15));
    const calls = Math.max(0, Math.round(2 + randn(rng) * 2));
    const spend = +(20 + (plan === 'premium' ? 40 : plan === 'standard' ? 20 : 0) + randn(rng) * 8).toFixed(2);
    const z = -1.2 + 0.55 * calls - 0.04 * tenure + (plan === 'basic' ? 0.9 : 0) - 0.01 * spend + randn(rng) * 0.6;
    const churned = 1 / (1 + Math.exp(-z)) > 0.5 ? 'yes' : 'no';
    lines.push([i, maybeMissing(age), maybeMissing(spend), tenure, calls, plan, maybeMissing(city), churned].join(','));
  }
  await fs.writeFile('data/sample/churn.csv', lines.join('\n') + '\n');
}

// ---- regression: house prices ----
{
  const lines = ['id,area_sqft,bedrooms,age_years,location,price'];
  const locFactor = { downtown: 1.35, suburb: 1.0, rural: 0.75 };
  for (let i = 1; i <= 500; i++) {
    const area = Math.round(600 + rng() * 2400);
    const bedrooms = Math.max(1, Math.min(6, Math.round(area / 650 + randn(rng) * 0.6)));
    const age = Math.round(rng() * 40);
    const location = choice(Object.keys(locFactor));
    const price = Math.round((area * 120 + bedrooms * 8000 - age * 900) * locFactor[location] + randn(rng) * 15000);
    lines.push([i, area, maybeMissing(bedrooms), age, maybeMissing(location, 0.03), price].join(','));
  }
  await fs.writeFile('data/sample/houses.csv', lines.join('\n') + '\n');
}

console.log('Wrote data/sample/churn.csv and data/sample/houses.csv');
