// TL1
int TL1_red = 2;
int TL1_yellow = 3;
int TL1_green = 4;

// TL2
int TL2_red = 5;
int TL2_yellow = 6;
int TL2_green = 7;

// TL3
int TL3_red = 8;
int TL3_yellow = 9;
int TL3_green = 10;

// TL4
int TL4_red = 11;
int TL4_yellow = 12;
int TL4_green = 13;

unsigned long previousMillis = 0;
const long interval = 10000; // 10 seconds
bool toggle = false;

void setup() {
  Serial.begin(115200);

  int pins[] = {TL1_red, TL1_yellow, TL1_green,
                TL2_red, TL2_yellow, TL2_green,
                TL3_red, TL3_yellow, TL3_green,
                TL4_red, TL4_yellow, TL4_green};

  for (int i = 0; i < 12; i++) {
    pinMode(pins[i], OUTPUT);
    digitalWrite(pins[i], LOW);
  }
}

void loop() {
  unsigned long currentMillis = millis();

  // default operation controlled via Serial
  if (Serial.available()) {
    String cmd = Serial.readStringUntil('\n');
    cmd.trim();

    if (cmd == "TL13_GREEN") {
      // TL1 & TL3 green, TL2 & TL4 red
      digitalWrite(TL1_red, LOW);
      digitalWrite(TL3_red, LOW);
      digitalWrite(TL1_green, HIGH);
      digitalWrite(TL3_green, HIGH);

      digitalWrite(TL2_green, LOW);
      digitalWrite(TL4_green, LOW);
      digitalWrite(TL2_red, HIGH);
      digitalWrite(TL4_red, HIGH);
    } 
    else if (cmd == "TL24_GREEN") {
      // TL2 & TL4 green, TL1 & TL3 red
      digitalWrite(TL2_red, LOW);
      digitalWrite(TL4_red, LOW);
      digitalWrite(TL2_green, HIGH);
      digitalWrite(TL4_green, HIGH);

      digitalWrite(TL1_green, LOW);
      digitalWrite(TL3_green, LOW);
      digitalWrite(TL1_red, HIGH);
      digitalWrite(TL3_red, HIGH);
    } 
    else if (cmd == "OFF") {
      int pins[] = {TL1_red, TL1_yellow, TL1_green,
                    TL2_red, TL2_yellow, TL2_green,
                    TL3_red, TL3_yellow, TL3_green,
                    TL4_red, TL4_yellow, TL4_green};
      for (int i = 0; i < 12; i++) {
        digitalWrite(pins[i], LOW);
      }
    }
  }
}
