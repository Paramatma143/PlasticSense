#include <Arduino.h>
#include <HX711.h>
#include <ESP32Servo.h>
#include <Preferences.h>
#include <LiquidCrystal_I2C.h>
#include <Wire.h>
#include <ctype.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

// ============================================================
// PlasticSense - ESP32 firmware
// HX711 load cell + SG90 servo + IR sensor + status LEDs
// + 16x2 I2C LCD (welcome / processing / result / thanks / error)
// ============================================================

// Pin configuration
constexpr int SERVO_PIN = 18;
constexpr int HX_DT = 19;
constexpr int HX_SCK = 23;
constexpr int IR_PIN = 27;
constexpr int LED_RED = 25;
constexpr int LED_YELLOW = 33;
constexpr int LED_GREEN = 32;

// Set true only because external servo power and common GND
// have been connected.
constexpr bool SERVO_POWER_READY = true;

// ------------------------------------------------------------
// Physical bins (the machine has exactly three)
// ------------------------------------------------------------
constexpr int BIN_CHEMICAL = 1;   // PVC / LDPE / PS
constexpr int BIN_MECHANICAL = 2;  // PET / HDPE / PP
constexpr int BIN_REJECTED = 3;   // unknown / unusable items

// HX711 calibration
constexpr float DEFAULT_CALIBRATION_FACTOR = -438.42f;
constexpr float MAX_REASONABLE_WEIGHT_G = 5000.0f;
constexpr float ZERO_DISPLAY_THRESHOLD_G = 2.0f;

// Tare settings
constexpr float TARE_STABLE_SPAN_G = 2.0f;
constexpr float TARE_ZERO_VERIFY_G = 3.0f;
constexpr unsigned long TARE_STABLE_TIMEOUT_MS = 5000;
// A restored tare is only trusted when the platform still reads this close to
// zero. A larger offset means an item is on the platform (or the scale was
// moved) and the boot must NOT silently tare it away.
constexpr float BOOT_ZERO_TOLERANCE_G = 5.0f;

// Servo settings: SG90 tested pulse range and movement speed.
// The three bin angles MUST be verified on the actual machine: they are the
// physical positions of bin 1 (chemical), bin 2 (mechanical) and bin 3
// (rejected) relative to SERVO_HOME.
constexpr int SERVO_HOME = 0;
constexpr int SERVO_BIN_CHEMICAL = 180;
constexpr int SERVO_BIN_MECHANICAL = 180;
constexpr int SERVO_BIN_REJECTED = 180;
constexpr int SERVO_STEP_DELAY_MS = 10;
constexpr int SERVO_MIN_US = 1000;
constexpr int SERVO_MAX_US = 2000;
constexpr unsigned long SERVO_RELEASE_DELAY_MS = 1200;

// Telemetry interval
constexpr unsigned long WEIGHT_INTERVAL_MS = 250;

// ------------------------------------------------------------
// 16x2 I2C LCD (status/result display)
// ------------------------------------------------------------
// The display is wired to the ESP32 on the SDA/SCL pins below and uses the
// LiquidCrystal_I2C backpack. The address is CONFIRMED AT BOOT: the firmware
// probes the two addresses these backpacks use (0x27 and 0x3F) and only
// drives the display when one of them answers, so a wrong address can never
// make the firmware believe it has a display.
constexpr bool LCD_ENABLED = true;
constexpr uint8_t LCD_I2C_ADDRESS = 0x27;   // primary (PCF8574 backpack)
constexpr uint8_t LCD_I2C_ADDRESS_ALT = 0x3F;  // PCF8574A backpack
constexpr uint8_t LCD_COLUMNS = 16;
constexpr uint8_t LCD_ROWS = 2;
constexpr int LCD_SDA_PIN = 21;
constexpr int LCD_SCL_PIN = 22;

// LCD flow timing (milliseconds).
constexpr unsigned long LCD_PAGE_MS = 2500;     // one result page
constexpr unsigned long LCD_THANKS_HOLD_MS = 3000;  // "Thanks!" dwell time
constexpr unsigned long LCD_ERROR_HOLD_MS = 5000;   // error message dwell time

// The host may only ask for these states; no free-form text is accepted.
enum LcdState {
  LCD_STATE_IDLE = 0,
  LCD_STATE_PROCESSING,
  LCD_STATE_RESULT,
  LCD_STATE_THANKS,
  LCD_STATE_ERROR,
  LCD_STATE_WAITING_CLEAR
};

// Whitelisted failure reasons. The host sends one of these codes, never an
// arbitrary message.
enum LcdErrorCode {
  LCD_ERR_DETECTION = 0,
  LCD_ERR_WEIGHT,
  LCD_ERR_ROUTE,
  LCD_ERR_SAVE,
  LCD_ERR_BUSY,
  LCD_ERR_TIMEOUT,
  LCD_ERR_UNKNOWN
};

// NVS keys
constexpr const char* NVS_NAMESPACE = "plasticsense";
constexpr const char* NVS_KEY_FACTOR = "hx_factor";
constexpr const char* NVS_KEY_OFFSET = "hx_offset";

// Hardware objects
HX711 scale;
Servo sorterServo;
Preferences nvPrefs;
// The LCD is created once its I2C address is known (see lcdInit).
LiquidCrystal_I2C* lcd = nullptr;

// State
bool scaleReady = false;
bool servoAttached = false;
bool tareInProgress = false;
bool preferencesReady = false;
bool lcdReady = false;
uint8_t lcdAddress = 0;

// LCD flow state.
LcdState lcdState = LCD_STATE_IDLE;
int lcdPage = 0;
unsigned long lcdPageDeadline = 0;
unsigned long lcdHoldDeadline = 0;
float lcdWeightGrams = 0.0f;
float lcdRewardRs = 0.0f;
int lcdPoints = 0;

float calibrationFactor = DEFAULT_CALIBRATION_FACTOR;

// Points counters pushed by the host (1 point per rupee of reward).
float pointsEarned = 0.0f;
float pointsTotal = 0.0f;

unsigned long lastWeightMs = 0;

char commandBuffer[160];
size_t commandLength = 0;

// ============================================================
// LEDs
// ============================================================

void setLEDs(bool red, bool yellow, bool green) {
  digitalWrite(LED_RED, red);
  digitalWrite(LED_YELLOW, yellow);
  digitalWrite(LED_GREEN, green);
}

// ============================================================
// LCD helpers
//
// The display follows the intake flow:
//
//   IDLE        "Hii Welcome to" / "PlasticSense"
//   PROCESSING  "Processing......" / "Please wait..."
//   RESULT      "Process Complete" / "Weight: 24.6 g"
//               "Reward: Rs 0.72" / "Points: 1"
//   THANKS      "Thanks!" / "Visit Again"
//   ERROR       "Error: <reason>" / "Please retry"
//   WAIT_CLEAR  "Remove item" / "Waiting..."
//
// Every line is padded to the real width of the display, so a shorter line
// never leaves the tail of the previous one behind.
// ============================================================

void lcdPrintRow(uint8_t row, const char* text) {
  if (!lcdReady) {
    return;
  }

  char line[LCD_COLUMNS + 1];

  size_t i = 0;
  for (; i < LCD_COLUMNS && text[i] != '\0'; i++) {
    line[i] = text[i];
  }
  for (; i < LCD_COLUMNS; i++) {
    line[i] = ' ';
  }
  line[LCD_COLUMNS] = '\0';

  lcd->setCursor(0, row);
  lcd->print(line);
}

void lcdWrite(const char* line1, const char* line2) {
  if (!LCD_ENABLED || !lcdReady) {
    return;
  }

  lcdPrintRow(0, line1);
  lcdPrintRow(1, line2);
}

void lcdShowIdle() {
  lcdState = LCD_STATE_IDLE;
  lcdPage = 0;
  lcdWrite("Hii Welcome to", "PlasticSense");
}

void lcdShowProcessing() {
  lcdState = LCD_STATE_PROCESSING;
  lcdPage = 0;
  lcdWrite("Processing......", "Please wait...");
}

void lcdShowResultPage(int page) {
  char line1[LCD_COLUMNS + 1];
  char line2[LCD_COLUMNS + 1];

  if (page == 0) {
    snprintf(line1, sizeof(line1), "Process Complete");
    snprintf(line2, sizeof(line2), "Weight: %.1f g", lcdWeightGrams);
  } else {
    snprintf(line1, sizeof(line1), "Reward: Rs %.2f", lcdRewardRs);
    snprintf(line2, sizeof(line2), "Points: %d", lcdPoints);
  }

  lcdPage = page;
  lcdWrite(line1, line2);
}

void lcdShowThanks() {
  lcdState = LCD_STATE_THANKS;
  lcdWrite("Thanks!", "Visit Again");
}

const char* lcdErrorLine(int code) {
  switch (code) {
    case LCD_ERR_DETECTION:
      return "Error: No item";
    case LCD_ERR_WEIGHT:
      return "Error: Weight";
    case LCD_ERR_ROUTE:
      return "Error: Route";
    case LCD_ERR_SAVE:
      return "Error: Save";
    case LCD_ERR_BUSY:
      return "Error: Busy";
    case LCD_ERR_TIMEOUT:
      return "Error: Timeout";
    default:
      return "Error";
  }
}

void lcdShowError(int code) {
  lcdState = LCD_STATE_ERROR;
  lcdWrite(lcdErrorLine(code), "Please retry");
}

void lcdShowWaitingClear() {
  lcdState = LCD_STATE_WAITING_CLEAR;
  lcdWrite("Remove item", "Waiting...");
}

// The IR sensor is ACTIVE LOW: HIGH (1) means the beam is clear.
bool lcdSensorClear() {
  return digitalRead(IR_PIN) == HIGH;
}

// Returns to the welcome screen, but only when the item was removed: an
// active sensor keeps the display in "Remove item" until the beam is clear.
void lcdReturnToIdle() {
  if (lcdSensorClear()) {
    lcdShowIdle();
  } else {
    lcdShowWaitingClear();
  }
}

// Advances the display: the result pages rotate, the thank-you and error
// screens are held for a moment and then the display returns to the welcome
// message.
void lcdTick() {
  if (!LCD_ENABLED || !lcdReady) {
    return;
  }

  unsigned long now = millis();

  if (lcdState == LCD_STATE_RESULT) {
    if ((int32_t)(now - lcdPageDeadline) >= 0) {
      if (lcdPage == 0) {
        lcdShowResultPage(1);
        lcdPageDeadline = now + LCD_PAGE_MS;
      } else {
        lcdShowThanks();
        lcdHoldDeadline = now + LCD_THANKS_HOLD_MS;
      }
    }
    return;
  }

  if (lcdState == LCD_STATE_THANKS) {
    if ((int32_t)(now - lcdHoldDeadline) >= 0) {
      lcdReturnToIdle();
    }
    return;
  }

  if (lcdState == LCD_STATE_ERROR) {
    if ((int32_t)(now - lcdHoldDeadline) >= 0) {
      lcdReturnToIdle();
    }
    return;
  }

  if (lcdState == LCD_STATE_WAITING_CLEAR) {
    if (lcdSensorClear()) {
      lcdShowIdle();
    }
    return;
  }
}

// ------------------------------------------------------------
// LCD bring-up
//
// The display is only driven when an I2C device actually answers on the
// configured bus, so the firmware never claims a display it does not have.
// ------------------------------------------------------------

bool lcdProbeAddress(uint8_t address) {
  Wire.beginTransmission(address);
  return Wire.endTransmission() == 0;
}

void lcdInit() {
  if (!LCD_ENABLED) {
    return;
  }

  Wire.begin(LCD_SDA_PIN, LCD_SCL_PIN);
  delay(100);
  Serial.println("I2C_SCAN_START");

  int devices = 0;

  for (uint8_t address = 8; address < 120; address++) {
    Wire.beginTransmission(address);
    if (Wire.endTransmission() == 0) {
      Serial.printf("I2C_FOUND:0x%02X\n", address);
      devices++;
    }
  }

  Serial.printf("I2C_SCAN_COMPLETE: %d devices\n", devices);

  delay(50);

  uint8_t candidates[2] = {LCD_I2C_ADDRESS, LCD_I2C_ADDRESS_ALT};

  for (uint8_t i = 0; i < 2; i++) {
    if (lcdProbeAddress(candidates[i])) {
      lcdAddress = candidates[i];
      break;
    }
  }

  if (lcdAddress == 0) {
    Serial.println("LCD_ABSENT");
    return;
  }

  lcd = new LiquidCrystal_I2C(lcdAddress, LCD_COLUMNS, LCD_ROWS);
  lcd->init();
  lcd->backlight();
  lcd->clear();
  lcdReady = true;

  Serial.printf("LCD_READY:0x%02X:%dx%d\n",
                lcdAddress, LCD_COLUMNS, LCD_ROWS);

  lcdShowIdle();
}


// ============================================================
// Servo movement - slow, one degree at a time
// ============================================================


void moveServoSlowly(int startAngle, int endAngle) {
  startAngle = constrain(startAngle, 0, 180);
  endAngle = constrain(endAngle, 0, 180);

  int step = (startAngle < endAngle) ? 1 : -1;

  Serial.printf("SERVO_MOVE_START:%d->%d\n",
                startAngle, endAngle);

  for (int angle = startAngle;
       angle != endAngle + step;
       angle += step) {
    sorterServo.write(angle);

    if (angle % 30 == 0) {
      Serial.printf("SERVO_ANGLE:%d\n", angle);
    }

    delay(SERVO_STEP_DELAY_MS);
  }

  Serial.printf("SERVO_MOVE_END:%d\n", endAngle);
}


// ============================================================
// HX711 stable reading helper
// ============================================================

bool captureStableBaseline(float* baselineOut,
                           unsigned long timeoutMs) {
  unsigned long start = millis();

  float readings[6];
  int count = 0;

  while (millis() - start < timeoutMs) {
    if (!scale.is_ready()) {
      delay(10);
      continue;
    }

    float value = scale.get_units(3);

    if (!isfinite(value)) {
      continue;
    }

    readings[count++] = value;

    if (count == 6) {
      float minimum = readings[0];
      float maximum = readings[0];
      float sum = 0.0f;

      for (int i = 0; i < 6; i++) {
        if (readings[i] < minimum) minimum = readings[i];
        if (readings[i] > maximum) maximum = readings[i];
        sum += readings[i];
      }

      if ((maximum - minimum) <= TARE_STABLE_SPAN_G) {
        *baselineOut = sum / 6.0f;
        return true;
      }

      // Slide the window forward by one reading.
      for (int i = 0; i < 5; i++) {
        readings[i] = readings[i + 1];
      }
      count = 5;
    }
  }

  return false;
}

bool verifyPostTareZero(float* zeroOut) {
  // Bounded wait: the ADC is usually mid-conversion right after tare(), so a
  // one-shot is_ready() check would intermittently report a failed tare.
  if (!scale.wait_ready_timeout(2000)) {
    *zeroOut = NAN;
    return false;
  }

  float zero = scale.get_units(5);
  *zeroOut = zero;

  return isfinite(zero) &&
         fabsf(zero) <= TARE_ZERO_VERIFY_G;
}

// ------------------------------------------------------------
// Tare offset persistence (NVS)
// ------------------------------------------------------------
// The empty-platform offset is the raw HX711 count of the platform with
// nothing on it. Storing it in NVS means the ESP32 does not have to tare
// again on every boot — and, more importantly, it can never tare away an
// item that was left on the platform.

void persistTareOffset() {
  if (!preferencesReady) {
    return;
  }

  long offset = scale.get_offset();
  nvPrefs.putLong(NVS_KEY_OFFSET, offset);
  Serial.printf("TARE_OFFSET_SAVED:%ld\n", offset);
}

bool restoreTareOffset() {
  if (!preferencesReady) {
    return false;
  }

  if (!nvPrefs.isKey(NVS_KEY_OFFSET)) {
    return false;
  }

  long offset = nvPrefs.getLong(NVS_KEY_OFFSET, 0);
  scale.set_offset(offset);
  Serial.printf("TARE_OFFSET_RESTORED:%ld\n", offset);
  return true;
}

// ============================================================
// Supported plastic types
// ============================================================

bool knownPolymer(const char* code) {
  static const char* known[] = {
    "PET", "HDPE", "PVC", "LDPE", "PP", "PS"
  };

  for (size_t i = 0; i < sizeof(known) / sizeof(known[0]); i++) {
    if (strcmp(code, known[i]) == 0) {
      return true;
    }
  }

  return false;
}

// ------------------------------------------------------------
// Bin helpers
// ------------------------------------------------------------

// The reject bin takes anything; the recycling bins only take their own
// polymer family. This keeps a wrong routing command from filling a
// recycling bin with material that does not belong there.
bool polymerFitsBin(const char* polymer, int bin) {
  switch (bin) {
    case BIN_CHEMICAL:
      return strcmp(polymer, "PVC") == 0 ||
             strcmp(polymer, "LDPE") == 0 ||
             strcmp(polymer, "PS") == 0;
    case BIN_MECHANICAL:
      return strcmp(polymer, "PET") == 0 ||
             strcmp(polymer, "HDPE") == 0 ||
             strcmp(polymer, "PP") == 0;
    case BIN_REJECTED:
      return true;  // manual sort bin: every polymer (and UNKNOWN) fits
    default:
      return false;
  }
}

const char* categoryForBin(int bin) {
  switch (bin) {
    case BIN_CHEMICAL:
      return "Chemical";
    case BIN_MECHANICAL:
      return "Mechanical";
    case BIN_REJECTED:
      return "Rejected";
    default:
      return "";
  }
}

int angleForBin(int bin) {
  switch (bin) {
    case BIN_CHEMICAL:
      return SERVO_BIN_CHEMICAL;
    case BIN_MECHANICAL:
      return SERVO_BIN_MECHANICAL;
    case BIN_REJECTED:
      return SERVO_BIN_REJECTED;
    default:
      return -1;
  }
}

// ============================================================
// Serial command processing
//
// PING
// TARE
// CAL?
// CAL:<factor>
// ROUTE:<polymer>:<bin_id>:<category>   (bin_id: 1=chemical, 2=mechanical, 3=rejected)
// POINTS:<earned>:<total>
// LCD:<IDLE|PROCESSING|RESULT:w:r:p|ERROR:CODE>   (intake display flow)
// ============================================================

void processCommand(char* command) {
  while (*command && isspace((unsigned char)*command)) {
    command++;
  }

  size_t len = strlen(command);

  while (len > 0 &&
         isspace((unsigned char)command[len - 1])) {
    command[--len] = '\0';
  }

  if (strcmp(command, "PING") == 0) {
    Serial.println("PONG");
    return;
  }

  // ----------------------------------------------------------
  // TARE: only use this when the platform is empty.
  // ----------------------------------------------------------

  if (strcmp(command, "TARE") == 0) {
    // Bounded wait: the command is often parsed immediately after the 4 Hz
    // weight read, when DOUT is still HIGH for the next conversion. Waiting
    // (max 2 s) avoids a spurious HX711_NOT_READY while never hanging.
    if (!scaleReady || !scale.wait_ready_timeout(2000)) {
      Serial.println("ERROR:HX711_NOT_READY");
      return;
    }

    tareInProgress = true;
    setLEDs(false, true, false);

    float baseline = 0.0f;

    if (!captureStableBaseline(
            &baseline, TARE_STABLE_TIMEOUT_MS)) {
      tareInProgress = false;
      setLEDs(false, false, true);
      Serial.println("ERROR:TARE_UNSTABLE");
      return;
    }

    if (!scale.wait_ready_timeout(2000)) {
      tareInProgress = false;
      setLEDs(false, false, true);
      Serial.println("ERROR:HX711_NOT_READY");
      return;
    }

    scale.tare(20);
    delay(100);

    float zero = 0.0f;
    bool verified = verifyPostTareZero(&zero);

    tareInProgress = false;
    setLEDs(false, false, true);

    if (!verified) {
      Serial.printf("ERROR:TARE_FAILED:%.2f\n", zero);
      return;
    }

    // Persist the new empty-platform offset so the next boot starts from a
    // known zero instead of taring whatever happens to be on the platform.
    persistTareOffset();

    Serial.println("TARE_COMPLETE");
    Serial.println("WEIGHT:0.00 g");
    return;
  }

  // ----------------------------------------------------------
  // CAL?: report the active calibration factor.
  // CAL:<factor>: update and save the calibration factor.
  // ----------------------------------------------------------

  if (strcmp(command, "CAL?") == 0) {
    Serial.printf("CAL:%.4f\n", calibrationFactor);
    return;
  }

  if (strncmp(command, "CAL:", 4) == 0) {
    if (!scaleReady) {
      Serial.println("ERROR:HX711_NOT_READY");
      return;
    }

    char* endp = nullptr;
    float factor = strtof(command + 4, &endp);

    if (endp == command + 4 ||
        *endp != '\0' ||
        !isfinite(factor) ||
        fabsf(factor) < 1e-6f) {
      Serial.println("ERROR:INVALID_CALIBRATION");
      return;
    }

    calibrationFactor = factor;
    scale.set_scale(calibrationFactor);

    if (preferencesReady) {
      nvPrefs.putFloat(NVS_KEY_FACTOR, calibrationFactor);
    }

    Serial.printf("CAL_COMPLETE:%.4f\n", calibrationFactor);
    return;
  }

  // ----------------------------------------------------------
  // ROUTE:<polymer>:<bin_id>:<category>
  //
  // Example:
  // ROUTE:PET:2:Mechanical
  //
  // bin_id is the physical bin number:
  //   1 = chemical, 2 = mechanical, 3 = rejected (manual sort)
  //
  // Python should send this only after valid camera
  // classification and stable-weight checks.
  // ----------------------------------------------------------

  if (strncmp(command, "ROUTE:", 6) == 0) {
    char routeCopy[160];

    strncpy(routeCopy, command + 6, sizeof(routeCopy) - 1);
    routeCopy[sizeof(routeCopy) - 1] = '\0';

    char* polymer = strtok(routeCopy, ":");
    char* binId = strtok(nullptr, ":");
    char* category = strtok(nullptr, ":");

    if (!polymer || !binId || !category ||
        strtok(nullptr, ":") != nullptr) {
      Serial.println("ERROR:INVALID_ROUTE_FORMAT");
      return;
    }

    // The bin id must be one of the three physical bins.
    int bin = 0;
    if (strlen(binId) != 1 || binId[0] < '1' || binId[0] > '3') {
      Serial.println("ERROR:INVALID_BIN_ID");
      return;
    }
    bin = binId[0] - '0';

    // The category must match the bin it is routed to.
    if (strcmp(category, categoryForBin(bin)) != 0) {
      Serial.println("ERROR:BIN_CATEGORY_MISMATCH");
      return;
    }

    // The reject bin accepts an unknown polymer; the recycling bins do not.
    if (bin != BIN_REJECTED && !knownPolymer(polymer)) {
      Serial.println("ERROR:UNKNOWN_POLYMER");
      return;
    }

    if (!polymerFitsBin(polymer, bin)) {
      Serial.println("ERROR:BIN_POLYMER_MISMATCH");
      return;
    }

    if (!servoAttached || !SERVO_POWER_READY) {
  Serial.printf(
    "DEBUG: SERVO_POWER_READY=%d, servoAttached=%d\n",
    SERVO_POWER_READY,
    servoAttached
  );
  Serial.println("ERROR:SERVO_POWER_NOT_READY");
  return;
}

    int targetAngle = angleForBin(bin);

    if (targetAngle < 0) {
      Serial.println("ERROR:UNKNOWN_ROUTE_CATEGORY");
      return;
    }

    Serial.printf("ROUTE_ACCEPTED:%s:%s:%s\n",
                  polymer, binId, category);

    setLEDs(false, true, false);

    // Slowly move from the home position to the bin position.
    moveServoSlowly(SERVO_HOME, targetAngle);

    // Give the item time to fall through the flap.
    delay(SERVO_RELEASE_DELAY_MS);

    // Slowly return the servo to the home position.
    moveServoSlowly(targetAngle, SERVO_HOME);

    setLEDs(false, false, true);

    Serial.printf("ROUTE_COMPLETE:%s:%s\n",
                  polymer, binId);
    return;
  }

  // ----------------------------------------------------------
  // POINTS:<earned>:<total>
  //
  // Pushes the gamification counters to the display. The host only
  // sends them AFTER the transaction was recorded, so the display can
  // never show points for a transaction that was not saved.
  // ----------------------------------------------------------

  if (strncmp(command, "POINTS:", 7) == 0) {
    char* endp = nullptr;
    float earned = strtof(command + 7, &endp);

    if (endp == command + 7 || *endp != ':') {
      Serial.println("ERROR:INVALID_POINTS_FORMAT");
      return;
    }

    const char* totalText = endp + 1;
    char* endp2 = nullptr;
    float total = strtof(totalText, &endp2);

    if (endp2 == totalText || *endp2 != '\0' ||
        !isfinite(earned) || !isfinite(total) ||
        earned < 0.0f || total < 0.0f) {
      Serial.println("ERROR:INVALID_POINTS_FORMAT");
      return;
    }

    pointsEarned = earned;
    pointsTotal = total;

    // The display now follows the intake flow (welcome / processing /
    // result), so the counters are stored but they never overwrite it.

    Serial.printf("POINTS_COMPLETE:%.2f:%.2f\n", pointsEarned, pointsTotal);
    return;
  }

  // ----------------------------------------------------------
  // LCD:<state>[:<values>]
  //
  // The host drives the display with a small, VALIDATED protocol. No
  // free-form text is accepted: only the states below and, for RESULT, the
  // three numeric values of the recorded transaction.
  //
  //   LCD:IDLE
  //   LCD:PROCESSING
  //   LCD:RESULT:<weight_g>:<reward_rs>:<points>
  //   LCD:ERROR:<code>
  //
  // <code> is one of: DETECTION, WEIGHT, ROUTE, SAVE, BUSY, TIMEOUT, UNKNOWN
  // ----------------------------------------------------------

  if (strncmp(command, "LCD:", 4) == 0) {
    char lcdCopy[160];

    strncpy(lcdCopy, command + 4, sizeof(lcdCopy) - 1);
    lcdCopy[sizeof(lcdCopy) - 1] = '\0';

    char* state = strtok(lcdCopy, ":");
    if (!state || state[0] == '\0') {
      Serial.println("LCD_ERROR:INVALID_FORMAT");
      return;
    }

    if (strcmp(state, "IDLE") == 0) {
      if (strtok(nullptr, ":") != nullptr) {
        Serial.println("LCD_ERROR:INVALID_FORMAT");
        return;
      }
      lcdReturnToIdle();
      Serial.println("LCD_OK:IDLE");
      return;
    }

    if (strcmp(state, "PROCESSING") == 0) {
      if (strtok(nullptr, ":") != nullptr) {
        Serial.println("LCD_ERROR:INVALID_FORMAT");
        return;
      }
      lcdShowProcessing();
      Serial.println("LCD_OK:PROCESSING");
      return;
    }

    if (strcmp(state, "RESULT") == 0) {
      char* weightText = strtok(nullptr, ":");
      char* rewardText = strtok(nullptr, ":");
      char* pointsText = strtok(nullptr, ":");

      if (!weightText || !rewardText || !pointsText ||
          strtok(nullptr, ":") != nullptr) {
        Serial.println("LCD_ERROR:INVALID_FORMAT");
        return;
      }

      char* endp = nullptr;
      float weight = strtof(weightText, &endp);
      if (endp == weightText || *endp != '\0' || !isfinite(weight) ||
          weight < 0.0f || weight > MAX_REASONABLE_WEIGHT_G) {
        Serial.println("LCD_ERROR:INVALID_VALUE");
        return;
      }

      char* endp2 = nullptr;
      float reward = strtof(rewardText, &endp2);
      if (endp2 == rewardText || *endp2 != '\0' || !isfinite(reward) ||
          reward < 0.0f || reward > 100000.0f) {
        Serial.println("LCD_ERROR:INVALID_VALUE");
        return;
      }

      char* endp3 = nullptr;
      long points = strtol(pointsText, &endp3, 10);
      if (endp3 == pointsText || *endp3 != '\0' || points < 0 || points > 1000000) {
        Serial.println("LCD_ERROR:INVALID_VALUE");
        return;
      }

      lcdWeightGrams = weight;
      lcdRewardRs = reward;
      lcdPoints = (int)points;

      lcdState = LCD_STATE_RESULT;
      lcdShowResultPage(0);
      lcdPageDeadline = millis() + LCD_PAGE_MS;

      Serial.printf("LCD_OK:RESULT:%.1f:%.2f:%d\n",
                    lcdWeightGrams, lcdRewardRs, lcdPoints);
      return;
    }

    if (strcmp(state, "ERROR") == 0) {
      char* codeText = strtok(nullptr, ":");
      if (!codeText || strtok(nullptr, ":") != nullptr) {
        Serial.println("LCD_ERROR:INVALID_FORMAT");
        return;
      }

      int code = LCD_ERR_UNKNOWN;
      if (strcmp(codeText, "DETECTION") == 0) {
        code = LCD_ERR_DETECTION;
      } else if (strcmp(codeText, "WEIGHT") == 0) {
        code = LCD_ERR_WEIGHT;
      } else if (strcmp(codeText, "ROUTE") == 0) {
        code = LCD_ERR_ROUTE;
      } else if (strcmp(codeText, "SAVE") == 0) {
        code = LCD_ERR_SAVE;
      } else if (strcmp(codeText, "BUSY") == 0) {
        code = LCD_ERR_BUSY;
      } else if (strcmp(codeText, "TIMEOUT") == 0) {
        code = LCD_ERR_TIMEOUT;
      } else if (strcmp(codeText, "UNKNOWN") != 0) {
        // An unknown code is rejected: the host may only use the whitelist.
        Serial.println("LCD_ERROR:INVALID_CODE");
        return;
      }

      lcdShowError(code);
      lcdHoldDeadline = millis() + LCD_ERROR_HOLD_MS;
      Serial.printf("LCD_OK:ERROR:%s\n", codeText);
      return;
    }

    Serial.println("LCD_ERROR:UNKNOWN_STATE");
    return;
  }

  if (command[0] != '\0') {
    Serial.println("ERROR:UNKNOWN_COMMAND");
  }
}

// ============================================================
// Read serial commands, one command per line
// ============================================================

void readSerialCommands() {
  while (Serial.available() > 0) {
    char c = (char)Serial.read();

    if (c == '\n') {
      commandBuffer[commandLength] = '\0';
      processCommand(commandBuffer);
      commandLength = 0;
    } else if (c != '\r') {
      if (commandLength < sizeof(commandBuffer) - 1) {
        commandBuffer[commandLength++] = c;
      } else {
        commandLength = 0;
        Serial.println("ERROR:COMMAND_TOO_LONG");
      }
    }
  }
}

// ============================================================
// Setup
// ============================================================

void setup() {
  Serial.begin(115200);
  delay(1000);

  pinMode(IR_PIN, INPUT);
  pinMode(LED_RED, OUTPUT);
  pinMode(LED_YELLOW, OUTPUT);
  pinMode(LED_GREEN, OUTPUT);

  setLEDs(false, false, true);
  pinMode(27, INPUT);
 Serial.println("IR_SENSOR_READY");

  // Initialize servo using the pulse range from your working test.
  
  // Initialize servo using the tested pulse range.
  if (SERVO_POWER_READY) {
    ESP32PWM::allocateTimer(0);
    sorterServo.setPeriodHertz(50);

    bool attachResult = sorterServo.attach(
        SERVO_PIN, SERVO_MIN_US, SERVO_MAX_US);

    servoAttached = sorterServo.attached();

    Serial.printf(
        "SERVO_DIAG: attachResult=%d, attached=%d\n",
        attachResult, servoAttached);

    if (servoAttached) {
      sorterServo.write(SERVO_HOME);
      delay(1000);
      Serial.println("SERVO_READY");
    } else {
      Serial.println("ERROR:SERVO_ATTACH_FAILED");
    }
  }


  // Initialize the load cell.
  scale.begin(HX_DT, HX_SCK);
  delay(400);

  scaleReady = scale.is_ready();

  if (scaleReady) {
    preferencesReady = nvPrefs.begin(NVS_NAMESPACE, false);

    float stored = DEFAULT_CALIBRATION_FACTOR;

    if (preferencesReady) {
      stored = nvPrefs.getFloat(
          NVS_KEY_FACTOR, DEFAULT_CALIBRATION_FACTOR);
    }

    calibrationFactor =
        (isfinite(stored) && fabsf(stored) >= 1e-6f)
            ? stored
            : DEFAULT_CALIBRATION_FACTOR;

    scale.set_scale(calibrationFactor);

    if (restoreTareOffset()) {
      // A saved tare exists: the platform was empty when it was taken.
      // Verify that it is still empty instead of re-taring blindly.
      float zero = NAN;

      if (scale.is_ready()) {
        zero = scale.get_units(5);
      }

      if (isfinite(zero) && fabsf(zero) <= BOOT_ZERO_TOLERANCE_G) {
        Serial.println("TARE_RESTORED");
      } else {
        Serial.printf(
            "WARNING:PLATFORM_NOT_ZERO:%.2f\n", zero);
        Serial.println(
            "Remove all weight from the platform and send TARE.");
      }
    } else {
      // First boot (or the stored offset was lost): take a guarded tare.
      Serial.println("Remove all weight from the platform.");
      delay(3000);

      if (scale.is_ready()) {
        float baseline = 0.0f;

        if (captureStableBaseline(
                &baseline, TARE_STABLE_TIMEOUT_MS)) {
          scale.tare(20);
          delay(100);

          float zero = 0.0f;

          if (verifyPostTareZero(&zero)) {
            persistTareOffset();
            Serial.println("Startup tare complete.");
          } else {
            Serial.printf(
                "WARNING:BOOT_TARE_UNSTABLE:%.2f\n", zero);
          }
        } else {
          Serial.println("WARNING:BOOT_TARE_UNSTABLE");
        }
      }
    }
  } else {
    Serial.println("ERROR:HX711_NOT_READY");
  }

  Serial.printf("CAL:%.4f\n", calibrationFactor);

  if (LCD_ENABLED) {
    lcdInit();
  }

  Serial.println("PLASTICSENSE_READY");
}

// ============================================================
// Main loop
// ============================================================

void loop() {
  static int previousIR = -1;
  static bool irInitialised = false;
  int currentIR = digitalRead(IR_PIN);

  if (!irInitialised) {
    // Publish the initial level only: boot is not a trigger edge, so no
    // OBJECT_DETECTED/NO_OBJECT event is emitted (an item already present at
    // boot must not start an intake session).
    previousIR = currentIR;
    irInitialised = true;
    Serial.printf("IR_INIT:%d\n", currentIR);
  } else if (currentIR != previousIR) {
    Serial.print("IR_STATE: ");
    Serial.println(currentIR);

    if (currentIR == LOW) {
      Serial.println("OBJECT_DETECTED");

      // A new item was placed: show the processing screen immediately. This
      // never touches the servo — routing still needs the operator's
      // confirmation. A result/thanks screen that is still being shown is
      // never replaced by a new trigger.
      if (lcdState == LCD_STATE_IDLE ||
          lcdState == LCD_STATE_WAITING_CLEAR ||
          lcdState == LCD_STATE_ERROR) {
        lcdShowProcessing();
      }
    } else {
      Serial.println("NO_OBJECT");
    }

    previousIR = currentIR;
  }

  readSerialCommands();

  // Display flow (rotating result pages, thank-you/error dwell, welcome
  // reset) — intentionally after readSerialCommands() so an LCD refresh can
  // never delay a route acknowledgement.
  lcdTick();

  if (scaleReady &&
      !tareInProgress &&
      millis() - lastWeightMs >= WEIGHT_INTERVAL_MS) {

    lastWeightMs = millis();

    if (scale.is_ready()) {
      float weight = scale.get_units(5);

      if (isfinite(weight) &&
          fabsf(weight) <= MAX_REASONABLE_WEIGHT_G) {

        // Display small fluctuations around zero as 0.00 g.
        if (fabsf(weight) < ZERO_DISPLAY_THRESHOLD_G) {
          weight = 0.0f;
        }

        // Weight telemetry is reported on the serial link only; the LCD
        // follows the intake flow and must not be overwritten by the 4 Hz
        // weight stream.
        Serial.printf("WEIGHT:%.2f g\n", weight);
      } else {
        Serial.println("WEIGHT_ERROR:OUT_OF_RANGE");
      }
    } else {
      Serial.println("HX711:NOT_READY");
    }
  }

  delay(1);
}