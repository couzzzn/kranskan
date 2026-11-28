const path = require('node:path');
const { IOSConfig, withXcodeProject } = require('expo/config-plugins');

module.exports = function withModelAssets(config, { names }) {
  return withXcodeProject(config, (mod) => {
    const project = mod.modResults;
    IOSConfig.XcodeUtils.ensureGroupRecursively(project, 'Resources');
    for (const name of names) {
      IOSConfig.XcodeUtils.addResourceFileToGroup({
        filepath: path.posix.join('../assets/models', name),
        groupName: 'Resources',
        project,
        isBuildFile: true,
      });
    }
    return mod;
  });
};
