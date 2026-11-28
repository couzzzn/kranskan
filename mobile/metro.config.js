const { getDefaultConfig } = require('expo/metro-config');

const config = getDefaultConfig(__dirname);
config.resolver.assetExts.push('tflite', 'txt', 'json');
config.resolver.resolveRequest = (context, name, platform) => {
  const modelJson = /(?:^|\/)assets\/models\/[^/]+\.json$/.test(name);
  if (modelJson) return context.resolveRequest(context, name, platform);
  const assetExts = new Set(context.assetExts);
  assetExts.delete('json');
  return context.resolveRequest({ ...context, assetExts }, name, platform);
};

module.exports = config;
