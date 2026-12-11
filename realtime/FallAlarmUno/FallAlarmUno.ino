// Arduino Uno R3: receive one-byte state + newline from Python.
const byte GREEN=4,YELLOW=5,RED=6,BUZZ=7;
const bool PASSIVE_BUZZER = false;
const bool ACTIVE_LOW = false;
const bool BUZZ_ENABLED = true;
char state='U'; bool latched=false; unsigned long lastRx=0;
void buzzer(bool on){
 if(!BUZZ_ENABLED) on=false;
 if(PASSIVE_BUZZER){if(on) tone(BUZZ,2000); else noTone(BUZZ);}
 else digitalWrite(BUZZ,(on != ACTIVE_LOW)?HIGH:LOW);
}
void setup(){
 pinMode(GREEN,OUTPUT);pinMode(YELLOW,OUTPUT);pinMode(RED,OUTPUT);
 digitalWrite(BUZZ,ACTIVE_LOW?HIGH:LOW);pinMode(BUZZ,OUTPUT);buzzer(false);
 Serial.begin(115200);lastRx=millis();
}
void loop(){
 while(Serial.available()){
  char c=Serial.read();
  if(c=='F'||c=='N'||c=='S'||c=='U'||c=='A'){
   lastRx=millis();
   if(c=='F') latched=true;
   if(c=='A'){latched=false;state='U';}
   else state=c;
  }
 }
 unsigned long now=millis();
 bool offline=(now-lastRx)>1500UL;
 digitalWrite(RED,latched);
 digitalWrite(GREEN,!latched&&!offline&&state=='N');
 digitalWrite(YELLOW,!latched&&((!offline&&state=='S')||((offline||state=='U')&&((now/500)%2))));
 static bool old=false;
 bool sound=latched&&((now/300)%2==0);
 if(sound!=old){buzzer(sound);old=sound;}
}
