import { ScrollView, Switch, Text, View } from 'react-native';
import { useLocale } from '../i18n';
import type { ModelContract } from '../ml/contract';
import { defaultSettings, useSettings, useStore } from '../store/app';
import { Action, Intro, Screen, Section, ValueRow, styles } from '../ui/components';
import { colors } from '../ui/theme';

function Stepper({
  label,
  value,
  min,
  max,
  step = 1,
  percent,
  onChange,
}: {
  label: string;
  value: number;
  min: number;
  max: number;
  step?: number;
  percent?: boolean;
  onChange: (value: number) => void;
}) {
  const { t } = useLocale();
  const set = (amount: number) =>
    onChange(Math.max(min, Math.min(max, Number((value + amount).toFixed(2)))));
  return (
    <View style={styles.valueRow}>
      <Text style={[styles.ink, styles.valueLabel]}>{label}</Text>
      <View style={styles.inline}>
        <Action
          label={`${t.decrease} · ${label}`}
          icon="remove"
          compact
          onPress={() => set(-step)}
          disabled={value <= min}
        />
        <Text style={styles.metric}>{percent ? `${Math.round(value * 100)}%` : value}</Text>
        <Action
          label={`${t.increase} · ${label}`}
          icon="add"
          compact
          onPress={() => set(step)}
          disabled={value >= max}
        />
      </View>
    </View>
  );
}

export function SettingsScreen({ contract }: { contract: ModelContract }) {
  const { t } = useLocale();
  const settings = useSettings();
  const change = useStore((state) => state.setSettings);
  return (
    <Screen>
      <ScrollView contentContainerStyle={styles.content}>
        <Intro title={t.settings} />
        <Section label={t.recognition}>
          <Stepper
            label={t.detectorThreshold}
            value={settings.detectionThreshold}
            min={0}
            max={1}
            step={0.05}
            percent
            onChange={(detectionThreshold) => change({ detectionThreshold })}
          />
          <Stepper
            label={t.classifierThreshold}
            value={settings.classificationThreshold}
            min={0}
            max={1}
            step={0.05}
            percent
            onChange={(classificationThreshold) => change({ classificationThreshold })}
          />
          <Stepper
            label={t.nmsIou}
            value={settings.nmsIou}
            min={0}
            max={1}
            step={0.05}
            percent
            onChange={(nmsIou) => change({ nmsIou })}
          />
          <Stepper
            label={t.maxCrops}
            value={settings.maxCrops}
            min={1}
            max={Math.max(10, contract.classifier.max_crops)}
            onChange={(maxCrops) => change({ maxCrops })}
          />
          <Stepper
            label={t.topK}
            value={settings.topK}
            min={1}
            max={contract.classifier.output.shape[1]}
            onChange={(topK) => change({ topK })}
          />
        </Section>
        <Section label={t.performance}>
          <Text style={styles.ink}>{t.classifier}</Text>
          <View style={styles.inline}>
            <Action
              label="Float32"
              selected={settings.variant === 'float'}
              onPress={() => change({ variant: 'float' })}
            />
            <Action
              label="INT8"
              selected={settings.variant === 'int8'}
              onPress={() => change({ variant: 'int8' })}
            />
          </View>
          <Text style={styles.ink}>{t.delegate}</Text>
          <View style={styles.inline}>
            <Action
              label={t.acceleration}
              selected={settings.delegate === 'gpu'}
              onPress={() => change({ delegate: 'gpu' })}
            />
            <Action
              label={t.cpu}
              selected={settings.delegate === 'cpu'}
              onPress={() => change({ delegate: 'cpu' })}
            />
          </View>
          <Stepper
            label={t.targetFps}
            value={settings.targetFps}
            min={5}
            max={30}
            step={1}
            onChange={(targetFps) => change({ targetFps })}
          />
          <View style={styles.valueRow}>
            <Text style={[styles.ink, styles.valueLabel]}>{t.debug}</Text>
            <Switch
              accessibilityLabel={t.debug}
              value={settings.debug}
              onValueChange={(debug) => change({ debug })}
              trackColor={{ false: colors.border, true: colors.accentDark }}
              thumbColor={settings.debug ? colors.accent : colors.muted}
            />
          </View>
        </Section>
        <Section label={t.general}>
          <Text style={styles.ink}>{t.language}</Text>
          <View style={styles.inline}>
            <Action
              label={t.deviceLanguage}
              selected={settings.language === 'system'}
              onPress={() => change({ language: 'system' })}
            />
            <Action
              label="Polski"
              selected={settings.language === 'pl'}
              onPress={() => change({ language: 'pl' })}
            />
            <Action
              label="English"
              selected={settings.language === 'en'}
              onPress={() => change({ language: 'en' })}
            />
          </View>
          <ValueRow label={t.contractVersion} value={`v${contract.version}`} />
        </Section>
        <Action
          label={t.defaults}
          icon="refresh"
          onPress={() => change(defaultSettings(contract))}
        />
      </ScrollView>
    </Screen>
  );
}
