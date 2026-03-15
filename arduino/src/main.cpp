#include <Arduino.h>

const int redButtonPin = 4;  // the number of the pushbutton pin
const int blueButtonPin = 5;  // the number of the pushbutton pin
const int greenButtonPin = 6;  // the number of the pushbutton pin
const int redLightPin = 7;
const int greenLightPin = 8;

bool turn = 0; // 0 = Human move, 1 = Robot Move
bool gameActive = false;

// Button debouncing
unsigned long lastDebounceTime = 0;
const unsigned long debounceDelay = 50;

void setup() {
  // initialize the LED pin as an output:
  pinMode(greenLightPin, OUTPUT);
  pinMode(redLightPin, OUTPUT);
  // initialize the pushbutton pin as an input:
  pinMode(redButtonPin, INPUT_PULLUP);
  pinMode(greenButtonPin, INPUT_PULLUP);
  pinMode(blueButtonPin, INPUT_PULLUP);
  
  Serial.begin(9600);
  Serial.println("READY"); // Signal that Arduino is ready
  Serial.flush();
}

void turnOnSequence() {
  for (int i = 0; i < 10; i++) {
    digitalWrite(greenLightPin, HIGH);
    delay(200);
    digitalWrite(greenLightPin, LOW);
    
    if (i < 5){
      digitalWrite(redLightPin, HIGH);
      delay(200);
      digitalWrite(redLightPin, LOW);
    } else {
      delay(100);
    }
  }
}

void turnOffSequence() {
  for (int i = 0; i < 10; i++) {
    digitalWrite(redLightPin, HIGH);
    delay(200);
    digitalWrite(redLightPin, LOW);
    
     if (i <= 5) {
      digitalWrite(greenLightPin, HIGH);
      delay(200);
      digitalWrite(greenLightPin, LOW);
    } else {
      delay(100);
    }   
  }
}

void switchTurn(int turn) {
  digitalWrite(turn ? redLightPin : greenLightPin, HIGH);
  digitalWrite(turn ? greenLightPin : redLightPin, LOW);
}

void setLights(bool red, bool green) {
  digitalWrite(redLightPin, red ? HIGH : LOW);
  digitalWrite(greenLightPin, green ? HIGH : LOW);
}

void loop() {
  // Handle incoming serial commands from Python
  if (Serial.available() > 0) {
    String command = Serial.readStringUntil('\n');
    command.trim();

    if (command == "START") {
      gameActive = true;
      turn = 0;
      turnOnSequence();
      digitalWrite(greenLightPin, HIGH);
      Serial.println("GAME_STARTED");
      Serial.flush();
    }
    else if (command == "RESET") {
      gameActive = false;
      turn = 0;
      turnOffSequence();
      Serial.println("GAME_RESET");
      Serial.flush();
    }
    else if (command == "SWITCH_TURN") {
      if (gameActive) {
        turn = !turn;
        Serial.println(turn ? "TURN_ROBOT" : "TURN_HUMAN");
        Serial.flush();
        switchTurn(turn);
      }
    }
  }

  // Read physical buttons
  static bool lastGreen = HIGH, lastRed = HIGH;
  bool greenButtonState = digitalRead(greenButtonPin);
  bool blueButtonState = digitalRead(blueButtonPin);
  bool redButtonState = digitalRead(redButtonPin);

  // Green button - Start game (hold for 3 seconds)
  if (greenButtonState == LOW && lastGreen == HIGH) {
    delay(3000);
    if (digitalRead(greenButtonPin) == LOW && !gameActive) {
      gameActive = true;
      turn = 0;
      turnOnSequence();
      digitalWrite(greenLightPin, HIGH);
      Serial.println("BTN_START");
      Serial.flush();
    }
  }

  // Red button - End game (hold for 3 seconds)
  if (redButtonState == LOW && lastRed == HIGH) {
    delay(3000);
    if (digitalRead(redButtonPin) == LOW && gameActive) {
      gameActive = false;
      turnOffSequence();
      Serial.println("BTN_RESET");
      Serial.flush();
    }
  }

  // Blue button - Switch turn (instant)
  if (blueButtonState == LOW && gameActive) {
    delay(600); // Debounce
    turn = !turn;
    Serial.println("BTN_SWITCH");
    Serial.flush();
    switchTurn(turn);
  }

  lastGreen = greenButtonState;
  lastRed = redButtonState;
  
  delay(10); // Delay to prevent serial flooding
}
