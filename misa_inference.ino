#include <Wire.h>
#include <math.h>
#include "TremorModel.h"

static const uint8_t MPU_ADDR = 0x68;
static const int MOTOR_PIN = 25;

static const int SAMPLE_DELAY_MS = 20;
static const int WINDOW_SAMPLES = 50;

static const float ACC_SCALE = 16384.0f;
static const float GYRO_SCALE = 131.0f;

float acc_mag_buf[WINDOW_SAMPLES];
float gyro_mag_buf[WINDOW_SAMPLES];

Eloquent::ML::Port::RandomForest rf_model;

void writeMpuReg(uint8_t reg, uint8_t val) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(reg);
  Wire.write(val);
  Wire.endTransmission(true);
}

bool readMpuRaw(int16_t &ax, int16_t &ay, int16_t &az,
                int16_t &gx, int16_t &gy, int16_t &gz) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x3B);
  if (Wire.endTransmission(false) != 0) {
    return false;
  }

  uint8_t bytesReceived = Wire.requestFrom(MPU_ADDR, (uint8_t)14, (uint8_t)true);
  if (bytesReceived < 14) {
    return false;
  }

  ax = (int16_t)((Wire.read() << 8) | Wire.read());
  ay = (int16_t)((Wire.read() << 8) | Wire.read());
  az = (int16_t)((Wire.read() << 8) | Wire.read());
  (void)Wire.read();
  (void)Wire.read();
  gx = (int16_t)((Wire.read() << 8) | Wire.read());
  gy = (int16_t)((Wire.read() << 8) | Wire.read());
  gz = (int16_t)((Wire.read() << 8) | Wire.read());
  return true;
}

float computeStd(const float *buf, int n) {
  float sum = 0.0f;
  for (int i = 0; i < n; i++) {
    sum += buf[i];
  }
  float mean = sum / n;

  float sq_diff_sum = 0.0f;
  for (int i = 0; i < n; i++) {
    float diff = buf[i] - mean;
    sq_diff_sum += diff * diff;
  }
  return sqrtf(sq_diff_sum / n);
}

float computeMax(const float *buf, int n) {
  float peak = buf[0];
  for (int i = 1; i < n; i++) {
    if (buf[i] > peak) {
      peak = buf[i];
    }
  }
  return peak;
}

void setup() {
  Serial.begin(115200);
  delay(500);

  pinMode(MOTOR_PIN, OUTPUT);
  digitalWrite(MOTOR_PIN, LOW);

  Wire.begin(21, 22);
  writeMpuReg(0x6B, 0x00);
  delay(100);

  Serial.println("Misa Synergy inference ready.");
}

void loop() {
  int collected = 0;

  while (collected < WINDOW_SAMPLES) {
    int16_t raw_ax, raw_ay, raw_az, raw_gx, raw_gy, raw_gz;
    if (readMpuRaw(raw_ax, raw_ay, raw_az, raw_gx, raw_gy, raw_gz)) {
      float ax = raw_ax / ACC_SCALE;
      float ay = raw_ay / ACC_SCALE;
      float az = raw_az / ACC_SCALE;

      float gx = raw_gx / GYRO_SCALE;
      float gy = raw_gy / GYRO_SCALE;
      float gz = raw_gz / GYRO_SCALE;

      acc_mag_buf[collected] = sqrtf(ax * ax + ay * ay + az * az);
      gyro_mag_buf[collected] = sqrtf(gx * gx + gy * gy + gz * gz);
      collected++;
    }
    delay(SAMPLE_DELAY_MS);
  }

  float acc_std = computeStd(acc_mag_buf, WINDOW_SAMPLES);
  float acc_peak = computeMax(acc_mag_buf, WINDOW_SAMPLES);
  float gyro_std = computeStd(gyro_mag_buf, WINDOW_SAMPLES);

  float features[3] = {acc_std, acc_peak, gyro_std};
  int pred = rf_model.predict(features);

  if (pred == 1) {
    digitalWrite(MOTOR_PIN, HIGH);
  } else {
    digitalWrite(MOTOR_PIN, LOW);
  }

  Serial.print("acc_std=");
  Serial.print(acc_std, 4);
  Serial.print(" acc_peak=");
  Serial.print(acc_peak, 4);
  Serial.print(" gyro_std=");
  Serial.print(gyro_std, 4);
  Serial.print(" -> pred=");
  Serial.println(pred);
}
