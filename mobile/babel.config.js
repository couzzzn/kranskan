const frameWorklets =
  /[\\/]src[\\/](?:camera|ml)[\\/]|[\\/]node_modules[\\/](?:react-native-vision-camera|vision-camera-resize-plugin|react-native-worklets-core)[\\/]/;

module.exports = function (api) {
  api.cache(true);
  // The camera and Skia use different worklet runtimes and metadata formats.
  return {
    presets: [['babel-preset-expo', { reanimated: false }]],
    overrides: [
      { test: frameWorklets, plugins: ['react-native-worklets-core/plugin'] },
      { exclude: frameWorklets, plugins: ['react-native-reanimated/plugin'] },
    ],
  };
};
