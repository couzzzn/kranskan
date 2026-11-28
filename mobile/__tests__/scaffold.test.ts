test('the Metro asset list contains the model formats', () => {
  // Metro exposes its configuration as CommonJS.
  // eslint-disable-next-line @typescript-eslint/no-require-imports
  const config: { resolver: { assetExts: string[] } } = require('../metro.config');
  expect(config.resolver.assetExts).toEqual(expect.arrayContaining(['tflite', 'txt', 'json']));
});
