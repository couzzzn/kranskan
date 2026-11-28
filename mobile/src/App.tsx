import { DarkTheme, NavigationContainer } from '@react-navigation/native';
import { createNativeStackNavigator } from '@react-navigation/native-stack';
import { useEffect, useState } from 'react';
import { ActivityIndicator, StatusBar, StyleSheet, Text, View } from 'react-native';
import { SafeAreaProvider } from 'react-native-safe-area-context';
import { useLocale } from './i18n';
import { openModelBundle, type ModelBundle } from './ml/models';
import type { Routes } from './navigation';
import { BenchmarkScreen } from './screens/BenchmarkScreen';
import { CameraScreen } from './screens/CameraScreen';
import { HistoryScreen } from './screens/HistoryScreen';
import { SettingsScreen } from './screens/SettingsScreen';
import { defaultSettings, useStore } from './store/app';
import { Action, EmptyState, styles } from './ui/components';
import { colors } from './ui/theme';

const Stack = createNativeStackNavigator<Routes>();
const theme = {
  ...DarkTheme,
  colors: {
    ...DarkTheme.colors,
    primary: colors.accent,
    background: colors.background,
    text: colors.ink,
    border: colors.border,
    card: colors.background,
  },
};

function Kranskan() {
  const { t } = useLocale();
  const [bundle, setBundle] = useState<ModelBundle | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    let current = true;
    openModelBundle().then(
      (value) => {
        if (!current) return;
        useStore.getState().initialize(defaultSettings(value.contract));
        setBundle(value);
      },
      (failure: unknown) => {
        if (current) setError(String(failure));
      },
    );
    return () => {
      current = false;
    };
  }, [attempt]);

  if (!bundle) {
    return (
      <View style={local.loading}>
        {error ? (
          <EmptyState icon="warning-outline" title={t.modelFailure} detail={error}>
            <Action
              label={t.retry}
              icon="refresh"
              primary
              onPress={() => {
                setError(null);
                setAttempt(attempt + 1);
              }}
            />
          </EmptyState>
        ) : (
          <>
            <ActivityIndicator color={colors.accent} />
            <Text style={styles.muted}>{t.preparation}</Text>
          </>
        )}
      </View>
    );
  }

  return (
    <NavigationContainer theme={theme}>
      <Stack.Navigator
        screenOptions={{
          headerBackTitle: t.back,
          headerShadowVisible: false,
          headerTintColor: colors.ink,
        }}
      >
        <Stack.Screen name="Camera" options={{ headerShown: false }}>
          {(props) => <CameraScreen {...props} bundle={bundle} />}
        </Stack.Screen>
        <Stack.Screen name="Settings" options={{ title: t.settings }}>
          {() => <SettingsScreen contract={bundle.contract} />}
        </Stack.Screen>
        <Stack.Screen name="History" options={{ title: t.history }} component={HistoryScreen} />
        <Stack.Screen name="Benchmark" options={{ title: t.benchmark }}>
          {(props) => <BenchmarkScreen {...props} contractVersion={bundle.contract.version} />}
        </Stack.Screen>
      </Stack.Navigator>
    </NavigationContainer>
  );
}

const local = StyleSheet.create({
  loading: {
    flex: 1,
    alignItems: 'center',
    justifyContent: 'center',
    backgroundColor: colors.background,
    padding: 20,
    gap: 10,
  },
});

export default function App() {
  return (
    <SafeAreaProvider>
      <StatusBar barStyle="light-content" />
      <Kranskan />
    </SafeAreaProvider>
  );
}
