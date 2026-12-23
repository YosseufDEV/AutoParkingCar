/*
 * esp32_movement_receiver.ino
 * ----------------------------
 * Receiver side for the AutoParkingCar project (real hardware).
 *
 * The PC "brain" (main.py) connects to this ESP32 over Wi-Fi as a MOTOR client
 * (role 'M'): it sends a 1-byte tick 'G' each loop and expects back a JSON line
 * with a HIGH-LEVEL motion command:
 *     {"mode":"TURN",  "turn_target_deg":-90.0, "leg":1, "done":false}
 *     {"mode":"DRIVE", "pwm":165, "heading_hold_deg":0.0, "leg":1, "done":false}
 *     {"mode":"STOP",  "pwm":0, "leg":1, "done":false}
 *     {"mode":"PARKED","pwm":0, "leg":2, "done":true}
 *
 * THE ROTATION IS OFF-LOADED HERE. When mode=="TURN" the ESP32 rotates IN PLACE to
 * the commanded absolute heading using its GYRO (an MPU6050 via the DMP/raw gyro),
 * and STOPS when the gyro says it is aligned. When mode=="DRIVE" it drives both
 * wheels forward at `pwm` (>= PWM_MIN) and uses the gyro to hold that heading
 * straight. The brain only ever decides *what* heading to face / *how fast* to go.
 *
 * Wiring (example, L298N / TB6612 / DRV8833):
 *   Left  motor: PWML -> driver PWM, DIR_L -> driver direction
 *   Right motor: PWMR -> driver PWM, DIR_R -> driver direction
 *   MPU6050: SDA/SCL (default 21/22 on ESP32), VCC 3.3V, GND.
 *
 * Tune GYRO_SIGN / GYRO_OFFSET_DEG so the gyro's +rotation matches the brain's
 * +heading convention (image frame: +x right, +y DOWN, angles CCW-positive).
 */

#include <WiFi.h>
#include <Wire.h>
#include <MPU6050.h>   // https://github.com/jarzebski/Arduino-MPU6050  (or your lib)

// ---------------- Configure for your network ----------------
const char* WIFI_SSID     = "YOUR_WIFI_SSID";
const char* WIFI_PASSWORD = "YOUR_WIFI_PASSWORD";

// PC running main.py (use the PC's LAN IP; 127.0.0.1 will NOT work from the ESP32)
const char* BRAIN_HOST    = "192.168.1.50";
const uint16_t BRAIN_PORT = 5005;

// ---------------- Motor driver pins ----------------
const int PWML  = 25;   // left  PWM (analogWrite)
const int DIR_L = 26;   // left  direction
const int PWMR  = 27;   // right PWM
const int DIR_R = 14;   // right direction

// ESP32 analogWrite range is 0..255. Matches the PC PWM contract.
const int PWM_MIN = 100;   // must match config.PWM_MIN on the PC side
const int PWM_MAX = 255;

// ---------------- Gyro / rotation tuning ----------------
// Map gyro yaw into the brain's heading convention. If the car turns the WRONG way
// during a TURN, flip GYRO_SIGN to -1. Add GYRO_OFFSET_DEG to zero any bias.
const float GYRO_SIGN        =  1.0;
const float GYRO_OFFSET_DEG  =  0.0;
const float TURN_DONE_TOL_DEG = 4.0;    // stop the in-place turn within this
const int   TURN_PWM_MIN      = 130;    // min PWM while rotating in place (>= dead-zone)
const int   TURN_PWM_MAX      = 230;    // max PWM while rotating in place
const float TURN_GAIN         = 600.0;  // extra PWM per rad of remaining error
const int   HOLD_CORR_PWM     = 40;     // max differential PWM for straight-hold
const float HOLD_GAIN         = 2.0;    // straight-hold correction gain

MPU6050 mpu;
float gyro_yaw = 0.0;        // integrated gyro heading (rad), brain convention
unsigned long last_micros = 0;

WiFiClient client;

// ---------------- motor helpers ----------------
void setMotor(int pwm_pin, int dir_pin, int pwm) {
  pwm = constrain(pwm, -PWM_MAX, PWM_MAX);
  if (pwm == 0) {
    digitalWrite(dir_pin, LOW);
    analogWrite(pwm_pin, 0);
  } else {
    int m = abs(pwm);
    if (m < PWM_MIN) m = PWM_MIN;   // never stall a moving wheel
    digitalWrite(dir_pin, pwm > 0 ? HIGH : LOW);
    analogWrite(pwm_pin, m);
  }
}
void applyDrive(int left, int right) { setMotor(PWML, DIR_L, left);  setMotor(PWMR, DIR_R, right); }
void stopMotors()                   { applyDrive(0, 0); }

// ---------------- gyro heading ----------------
float currentHeadingDeg() {
  return GYRO_SIGN * degrees(gyro_yaw) + GYRO_OFFSET_DEG;
}

void updateGyro() {
  unsigned long now = micros();
  float dt = (now - last_micros) / 1e6f;
  last_micros = now;
  Vector norm = mpu.readNormalizeGyro();
  // Integrate yaw (Z). Sign chosen so +yaw increases heading in the brain's frame.
  gyro_yaw += radians(norm.ZAxis) * dt;
}

// ---------------- rotation / straight-hold (off-loaded) ----------------
void doTurn(float target_deg) {
  float cur = currentHeadingDeg();
  float err = target_deg - cur;
  while (err >  180) err -= 360;
  while (err < -180) err += 360;
  if (abs(err) <= TURN_DONE_TOL_DEG) { stopMotors(); return; }
  int dir = (err > 0) ? 1 : -1;
  int mag = constrain(TURN_PWM_MIN + (int)(TURN_GAIN * abs(radians(err))),
                      TURN_PWM_MIN, TURN_PWM_MAX);
  // rotate IN PLACE: opposite wheel directions
  applyDrive(dir * mag, -dir * mag);
}

void doDrive(int pwm, float hold_deg) {
  int left = pwm, right = pwm;
  if (!isnan(hold_deg)) {
    float err = hold_deg - currentHeadingDeg();
    while (err >  180) err -= 360;
    while (err < -180) err += 360;
    int corr = constrain((int)(HOLD_GAIN * err), -HOLD_CORR_PWM, HOLD_CORR_PWM);
    left  += corr;
    right -= corr;
  }
  applyDrive(left, right);
}

// ---------------- tiny JSON parser ----------------
// Extract a scalar after a given key. Handles the spaces emitted by Python's
// json.dumps(), quoted strings, numbers, and null without external libraries.
String getField(const String& s, const char* key) {
  int i = s.indexOf(key);
  if (i < 0) return "";
  int c = s.indexOf(':', i);
  if (c < 0) return "";
  int start = c + 1;
  while (start < (int)s.length()) {
    char ch = s.charAt(start);
    if (ch != ' ' && ch != '\t' && ch != '\r' && ch != '\n') break;
    start++;
  }
  if (start >= (int)s.length()) return "";

  // Quoted string: return its contents without the quotes.
  if (s.charAt(start) == '\"') {
    int end = start + 1;
    while (end < (int)s.length() && s.charAt(end) != '\"') end++;
    return s.substring(start + 1, end);
  }

  // Number, boolean, or null: stop at the next JSON delimiter.
  int end = start;
  while (end < (int)s.length()) {
    char ch = s.charAt(end);
    if (ch == ',' || ch == '}' || ch == '\r' || ch == '\n') break;
    end++;
  }
  String v = s.substring(start, end);
  v.trim();
  return v;
}

// ---------------- setup ----------------
void setup() {
  Serial.begin(115200);
  pinMode(PWML, OUTPUT);  pinMode(DIR_L, OUTPUT);
  pinMode(PWMR, OUTPUT);  pinMode(DIR_R, OUTPUT);
  stopMotors();

  Wire.begin(21, 22);
  while (!mpu.begin(MPU6050_SCALE_2000DPS, MPU6050_RANGE_2G)) {
    Serial.println("[ESP32] MPU6050 not found -- check wiring.");
    delay(500);
  }
  mpu.calibrateGyro();
  mpu.setThreshold(3);     // ignore tiny drift
  last_micros = micros();

  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  Serial.print("Connecting to Wi-Fi");
  while (WiFi.status() != WL_CONNECTED) { delay(300); Serial.print('.'); }
  Serial.println("\nWi-Fi connected: " + WiFi.localIP().toString());
}

// ---------------- loop ----------------
void loop() {
  updateGyro();

  if (!client.connected()) {
    stopMotors();
    Serial.println("[ESP32] Connecting to brain...");
    if (client.connect(BRAIN_HOST, BRAIN_PORT)) {
      client.print("M");                 // role byte
      Serial.println("[ESP32] Connected (role=M).");
    } else {
      delay(1000);
    }
    return;
  }

  client.print("G");                       // tick -> request next command
  String line = client.readStringUntil('\n');
  if (line.length() > 0) {
    String mode   = getField(line, "\"mode\"");
    int    pwm    = getField(line, "\"pwm\"").toInt();
    float  target = getField(line, "\"turn_target_deg\"").toFloat();
    String holdS  = getField(line, "\"heading_hold_deg\"");
    float  hold   = (holdS.length() && holdS != "null") ? holdS.toFloat() : NAN;

    if (mode == "TURN") {
      doTurn(target);
    } else if (mode == "DRIVE") {
      doDrive(pwm, hold);
    } else { // STOP / PARKED / unknown
      stopMotors();
    }
    if (getField(line, "\"done\"") == "true") {
      Serial.println("[ESP32] PARKED.");
    }
  }
  delay(20);  // ~50 Hz control rate
}
