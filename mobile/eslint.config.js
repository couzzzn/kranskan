const { defineConfig } = require('eslint/config');
const expo = require('eslint-config-expo/flat');
const globals = require('globals');

module.exports = defineConfig([
  expo,
  { files: ['**/*.cjs'], languageOptions: { globals: { ...globals.node } } },
  { ignores: ['android/**', 'ios/**', 'dist/**', 'assets/models/**', 'src/ml/generatedModels.ts'] },
  { files: ['**/*.ts', '**/*.tsx'], rules: { '@typescript-eslint/no-explicit-any': 'error' } },
]);
