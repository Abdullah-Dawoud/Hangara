"""The shopping list: which real moments we want from the free world (FSD50K, only its CC0 = public domain clips), and how to know a good one.
name | kind | labels in the catalogue | words wanted in its title or tags (any; + = must) | what it should sound like, for the listening judge | Arabic names"""

WISH = [q.split(" | ") for q in """
glass shatter | hit | Shatter,Glass | +glass break smash shatter window bottle | the sound of glass shattering and breaking | كسر ازاز,ازاز بيتكسر
plate smash | hit | Shatter,Dishes_and_pots_and_pans | plate dish ceramic pottery smash break | a ceramic plate smashing on the floor | طبق اتكسر
glass clink | hit | Chink_and_clink | glass clink cheers toast | glasses clinking together | كبايات بتخبط
dishes | hit | Dishes_and_pots_and_pans | dish plate pan pot kitchen | dishes and pans clattering in a kitchen | مواعين,أطباق
door open | hit | Door | +open door | a door opening | باب بيتفتح
door close | hit | Door,Slam | +clos door | a door closing | باب بيتقفل
door slam | hit | Slam | +slam door | a door slammed hard | رزعة باب
door squeak | hit | Squeak,Door | +door squeak creak hinge | an old door creaking open slowly | باب بيزيّق
sliding door | hit | Sliding_door | slid door | a sliding door | باب جرار
door knock wood | hit | Knock | +knock door wood | someone knocking on a wooden door | خبط على الباب
drawer | hit | Drawer_open_or_close | drawer open close | a drawer opening and closing | درج
cupboard | hit | Cupboard_open_or_close | cupboard cabinet closet | a cupboard door opening and closing | دولاب
doorbell | hit | Doorbell | doorbell bell door ding | a doorbell ringing ding dong | جرس الباب
keys | hit | Keys_jangling | +key jingl jangl | keys jangling | مفاتيح
lock | hit | Door,Mechanisms | +lock key unlock turn | a key turning in a door lock | قفل,كالون
light switch | hit | Mechanisms,Tick | +switch light click | a light switch click | كبس النور
phone ring | hit | Telephone,Ringtone | +ring phone telephone old | an old telephone ringing | تليفون بيرن
phone beep | hit | Telephone | dial tone busy beep | telephone dial tones | أزرار تليفون
phone vibrate | hit | Telephone,Buzz | +vibrat phone mobile cell | a mobile phone vibrating on a table | موبايل بيهز
camera shutter | hit | Camera | shutter camera click | a camera shutter click | كاميرا بتصور
keyboard typing | bed | Computer_keyboard,Typing | typing keyboard computer | typing on a computer keyboard | كتابة على كيبورد
typewriter | bed | Typewriter | typewriter | an old typewriter typing | آلة كاتبة
writing | bed | Writing | writing pencil pen paper | writing with a pen on paper | كتابة بقلم
paper crumple | hit | Crumpling_and_crinkling | +paper crumpl crinkl | crumpling a sheet of paper | ورقة بتتكرمش
paper tear | hit | Tearing | +paper tear rip | tearing a sheet of paper | ورقة بتتقطع
zipper | hit | Zipper_(clothing) | zip zipper | a zipper being closed | سوستة
scissors | hit | Scissors | scissors cut | scissors cutting | مقص
printer | bed | Printer | printer print | a printer printing | طابعة
clock ticking | bed | Tick-tock,Clock | tick clock tock | a clock ticking | ساعة بتتك
alarm clock | hit | Alarm,Clock | +alarm clock beep ring | an alarm clock ringing | منبه
microwave | hit | Microwave_oven | microwave beep door | a microwave oven running and beeping | ميكروويف
toilet flush | hit | Toilet_flush | flush toilet | a toilet flushing | سيفون
tap water | bed | Water_tap_and_faucet | tap faucet water sink | water running from a tap | حنفية
frying | bed | Frying_(food) | fry pan sizzle oil | food frying in a pan | طشة,قلي
boiling | bed | Boiling | boil kettle water | water boiling | مية بتغلي
kettle whistle | hit | Boiling,Hiss | +kettle whistl steam | a kettle whistling | براد بيصفر
pour drink | hit | Pour,Fill_(with_liquid) | pour glass water drink tea cup | pouring a drink into a glass | صب شاي,صب مية
stir cup | hit | Chink_and_clink,Cutlery_and_silverware | +spoon cup stir tea coffee mug | a spoon stirring in a tea cup | تقليب الشاي
eating crunch | hit | Chewing_and_mastication | crunch chew eat apple chips crisp | someone eating something crunchy | أكل,قرمشة
gulp | hit | Human_voice,Respiratory_sounds,Domestic_sounds_and_home_sounds | +drink gulp swallow sip slurp | someone drinking and gulping | شرب,بلع
cutlery set | hit | Cutlery_and_silverware | fork knife spoon cutlery | cutlery clinking on a plate | شوك وسكاكين
coin drop | hit | Coin_(dropping) | coin drop table | a coin dropping on a hard surface and spinning | عملة وقعت
cash register | hit | Mechanisms,Bell,Domestic_sounds_and_home_sounds | +cash +register till | a cash register opening ka-ching | كاشير,خزنة
hammer nail | hit | Hammer | hammer nail wood | hammering a nail into wood | شاكوش
drill | hit | Drill,Power_tool | drill electric | an electric drill | شنيور
hand saw | bed | Sawing | saw wood hand | sawing wood by hand | منشار
wood crack | hit | Crack,Wood | +wood crack break snap branch stick | a piece of wood snapping | خشب بيتكسر
metal hit | hit | Mechanisms,Thump_and_thud,Tools,Domestic_sounds_and_home_sounds | +metal hit bang impact clang pipe | hitting a big piece of metal | خبطة حديد
thump | hit | Thump_and_thud | thud thump drop fall heavy body | a heavy object falling on the floor with a thud | وقعة,هبدة
rattle chain | hit | Rattle,Mechanisms | +chain rattl | metal chains rattling | جنزير,سلاسل
whoosh fast | hit | Whoosh_and_swoosh_and_swish | whoosh swoosh swish fast swing | a fast whoosh passing by | هووش
sword swing | hit | Whoosh_and_swoosh_and_swish,Chink_and_clink,Tools | +sword blade knife draw metal | a sword being drawn | سيف
arrow | hit | Whoosh_and_swoosh_and_swish | arrow bow | an arrow being shot from a bow | سهم
explosion big | hit | Explosion,Boom | explo big bomb blast | a big explosion | انفجار
gun single | hit | Gunshot_and_gunfire | shot gun pistol rifle single | a single gunshot | طلقة
gun burst | hit | Gunshot_and_gunfire | machine automatic burst | machine gun fire | رشاش
fireworks show | bed | Fireworks | fireworks show | fireworks exploding in the sky | صواريخ العيد
fire crackle | bed | Fire,Crackle | +fire crackl campfire fireplace wood | a campfire crackling | نار
match | hit | Fire,Hiss,Scratching_(performance_technique) | +match strike light lit | a match being struck and lit | كبريت
lighter | hit | Fire,Mechanisms,Tick | +lighter zippo flint | a cigarette lighter | ولاعة
thunder crack | hit | Thunder,Thunderstorm | thunder close crack clap strike | a loud crack of thunder | رعد
rain heavy | bed | Rain | rain heavy | heavy rain falling | مطر جامد
rain light | bed | Rain,Raindrop | rain light drops soft | light rain drops | مطر خفيف
wind blowing | bed | Wind | wind blow strong | strong wind blowing | ريح
sea waves | bed | Waves_and_surf,Ocean | wave sea ocean beach shore | sea waves on a beach | موج,بحر
stream | bed | Stream,Trickle_and_dribble | stream river creek water brook | a small stream of water | ترعة,نهر
water splash | hit | Splash_and_splatter | splash water jump | a big splash in water | طشاش مية
water drop | hit | Drip | drip drop water | a single water drop falling | نقطة مية
bubbles | hit | Gurgling | bubbl gurgl water | bubbles in water | فقاقيع
footsteps wood | bed | Walk_and_footsteps | +wood walk floor steps footsteps | footsteps on a wooden floor | خطوات على خشب
footsteps gravel | bed | Walk_and_footsteps | gravel walk steps | footsteps walking on gravel | خطوات على زلط
footsteps street | bed | Walk_and_footsteps | concrete pavement street asphalt stone walk | footsteps on a street pavement | خطوات في الشارع
footsteps heels | bed | Walk_and_footsteps | +heel high shoes walk | a woman walking in high heels | كعب عالي
footsteps stairs | bed | Walk_and_footsteps | +stair steps up down walk | footsteps going up the stairs | طلوع السلم
footsteps leaves | bed | Walk_and_footsteps | leaves forest grass dry walk | footsteps on dry leaves | خطوات على ورق شجر
footsteps sand | bed | Walk_and_footsteps | sand snow beach walk | footsteps on sand | خطوات على رمل
running | bed | Run | run running jog | someone running | جري
clothes rustle | hit | Human_group_actions,Domestic_sounds_and_home_sounds,Crumpling_and_crinkling | +cloth fabric rustl jacket coat shirt | clothes rustling | هدوم
clapping hands | bed | Clapping | clap hands | hands clapping | تصقيف
applause crowd | bed | Applause | applause audience crowd theatre | a large audience applauding | تصفيق جمهور
crowd cheer | hit | Cheering | cheer crowd goal stadium | a crowd cheering | هتاف
crowd talking | bed | Chatter,Crowd | crowd people restaurant cafe talk | people chatting in a restaurant | زحمة ناس
market | bed | Crowd,Chatter | market bazaar street souk | a busy market with people | سوق
children playing | bed | Chatter,Child_speech_and_kid_speaking,Crowd | +child kid school playground play | children playing and shouting in a playground | عيال بتلعب
finger snap | hit | Finger_snapping | snap finger | a finger snap | طرقعة صوابع
man laugh | hit | Laughter,Chuckle_and_chortle | laugh +man male guy | a man laughing | راجل بيضحك
woman laugh | hit | Laughter,Giggle | laugh giggle +woman female girl lady | a woman laughing | ست بتضحك
child laugh | hit | Laughter,Giggle | laugh giggle +child kid baby boy | a child laughing | عيل بيضحك
evil laugh | hit | Laughter | +evil laugh villain witch maniac | an evil villain laugh | ضحكة شريرة
crowd laugh | hit | Laughter | laugh crowd audience group people | an audience laughing | جمهور بيضحك
baby cry | hit | Crying_and_sobbing | cry +baby infant child | a baby crying | عيل بيعيط
woman cry | hit | Crying_and_sobbing | cry sob woman female girl | a woman crying and sobbing | ست بتعيط
cough | hit | Cough | cough | a person coughing | كحة
sneeze | hit | Sneeze | sneeze | a person sneezing | عطسة
snore | hit | Breathing,Respiratory_sounds | +snor sleep | a person snoring | شخير
yawn | hit | Sigh,Breathing,Human_voice | +yawn | a person yawning | تتاوب
sigh | hit | Sigh | sigh | a person sighing | تنهيدة
gasp | hit | Gasp | gasp shock surprise | a person gasping in surprise | شهقة
breath heavy | hit | Breathing | breath heavy pant run | heavy breathing | نهجان
burp | hit | Burping_and_eructation | burp belch | a burp | تكريعة
fart | hit | Fart | fart | a fart | ضرطة
hiccup | hit | Respiratory_sounds,Human_voice | +hiccup hiccough | a hiccup | زغطة
kiss | hit | Human_voice,Domestic_sounds_and_home_sounds,Chewing_and_mastication | +kiss smooch | a kiss | بوسة
whistle person | hit | Human_voice,Wind_instrument_and_woodwind_instrument,Human_group_actions | +whistl man person human | a person whistling | تصفير
woman scream | hit | Screaming | scream woman female girl horror | a woman screaming in fear | ست بتصرخ
man scream | hit | Screaming,Yell,Shout | scream yell shout +man male | a man screaming | راجل بيصرخ
dog bark | hit | Bark,Dog | bark dog | a dog barking | كلب بيهوهو
dog growl | hit | Growling | growl dog | a dog growling | كلب بيزمجر
cat meow | hit | Meow | meow cat kitten | a cat meowing | قطة
cat purr | bed | Purr | purr cat | a cat purring | قطة مبسوطة
cat angry | hit | Hiss,Cat | +cat hiss angry fight | an angry cat hissing | قطة غضبانة
rooster crow | hit | Chicken_and_rooster | +rooster cock crow | a rooster crowing | ديك
chickens | bed | Chicken_and_rooster,Fowl | chicken hen cluck | chickens clucking | فراخ
cow | hit | Livestock_and_farm_animals_and_working_animals | +cow moo cattle | a cow mooing | بقرة,جاموسة
sheep baa | hit | Livestock_and_farm_animals_and_working_animals | +sheep lamb goat baa | a sheep bleating | خروف,معزة
donkey | hit | Livestock_and_farm_animals_and_working_animals,Animal | +donkey bray ass mule | a donkey braying | حمار
horse neigh | hit | Livestock_and_farm_animals_and_working_animals,Animal | +horse neigh whinny | a horse neighing | حصان بيصهل
horse walk | bed | Livestock_and_farm_animals_and_working_animals,Animal,Walk_and_footsteps | +horse hoof hooves carriage gallop trot clop | horse hooves on a road | حنطور,حوافر حصان
duck | hit | Fowl | +duck quack goose geese | a duck quacking | بطة
birds | bed | Chirp_and_tweet,Bird_vocalization_and_bird_call_and_bird_song | birds chirp morning tweet garden | birds chirping in the morning | عصافير
pigeon | hit | Bird,Bird_vocalization_and_bird_call_and_bird_song | +pigeon dove coo | a pigeon cooing | حمام
crow bird | hit | Crow | crow caw raven | a crow cawing | غراب
seagull | bed | Gull_and_seagull | gull seagull | seagulls calling | نورس
owl | hit | Bird,Wild_animals | +owl hoot | an owl hooting at night | بومة
frog | bed | Frog | frog croak pond | frogs croaking | ضفادع
crickets | bed | Cricket | cricket night insect | crickets at night | صراصير الليل
fly | hit | Insect,Buzz | +fly mosquito bee buzz wasp | a fly buzzing around | دبانة,ناموسة
wolf | hit | Wild_animals,Animal,Dog | +wolf howl coyote | a wolf howling | ديب
lion roar | hit | Wild_animals,Growling | +lion roar tiger bear | a lion roaring | أسد
monster roar | hit | Growling,Screaming,Animal | +monster creature beast zombie dragon dinosaur | a monster roaring | وحش
car horn beep | hit | Vehicle_horn_and_car_horn_and_honking | horn honk car beep | a car horn honking | كلاكس
car start engine | hit | Engine_starting | start car engine ignition | a car engine starting | عربية بتدور
car passing | hit | Car_passing_by | car pass by drive road | a car passing by | عربية بتعدي
car engine idle | bed | Idling | idle car engine | a car engine idling | موتور
car revving | hit | Accelerating_and_revving_and_vroom | rev car engine accelerat | a car engine revving | بنزين,تفحيط
car skid tires | hit | Screech,Car | +tire tyre skid screech brake drift | car tires screeching | فرامل
car door | hit | Car,Door,Slam | +car +door | a car door closing | باب عربية
car crash real | hit | Car,Explosion,Shatter,Slam | +crash car accident | a car crash | حادثة
truck | hit | Truck | truck lorry pass | a big truck passing | نقل
bus | hit | Bus | bus door stop engine | a bus stopping and its doors opening | أتوبيس
motorcycle | hit | Motorcycle | motorcycle motorbike scooter pass | a motorcycle passing | موتوسيكل,توك توك
traffic | bed | Traffic_noise_and_roadway_noise | traffic street city cars | busy city street traffic | زحمة شارع
train pass | hit | Train,Rail_transport | train pass rail | a train passing by | قطر
train horn | hit | Train,Rail_transport | +train horn whistle | a train horn | صفارة قطر
metro | hit | Subway_and_metro_and_underground | metro subway underground station | a subway train arriving at a station | مترو
airplane | hit | Fixed-wing_aircraft_and_airplane,Aircraft | plane jet fly over airplane | an airplane flying over | طيارة
helicopter | bed | Aircraft | +helicopter chopper | a helicopter flying | هليكوبتر
boat | bed | Boat_and_Water_vehicle | boat motor engine row ship | a motor boat | مركب
bicycle bell | hit | Bicycle_bell | bell bike bicycle | a bicycle bell | جرس عجلة
siren police | hit | Siren | police siren ambulance | a police siren | سرينة,إسعاف
alarm beep | hit | Alarm | alarm beep electronic warning | an electronic alarm beeping | إنذار
bell big | hit | Church_bell,Bell,Gong | church bell big toll | a big church bell tolling | جرس كبير
bell small | hit | Bell,Chime | small bell hand ring | a small hand bell ringing | جرس صغير
gong | hit | Gong | gong | a gong being struck | جونج
wind chimes | bed | Wind_chime | chime wind | wind chimes | أجراس هوا
tabla roll | hit | Tabla,Drum | darbuka doumbek tabla oriental arab drum | a darbuka drum rhythm | طبلة
tambourine | hit | Tambourine | tambourine riq | a tambourine shaking | رق,دف
drum roll | hit | Snare_drum,Drum | +roll drum snare | a snare drum roll | طبل تشويق
cymbal crash | hit | Crash_cymbal,Cymbal | crash cymbal | a cymbal crash | صاجات كبيرة
piano sad | hit | Piano | piano sad chord melody | a sad piano melody | بيانو حزين
guitar chord | hit | Acoustic_guitar,Strum | strum chord acoustic guitar | an acoustic guitar chord | جيتار
harp magic | hit | Harp | harp gliss | a magical harp glissando | هارب سحري
trumpet fanfare | hit | Trumpet | fanfare trumpet | a trumpet fanfare | نفير
swoosh magic | hit | Chime,Whoosh_and_swoosh_and_swish,Glockenspiel | magic fairy sparkle shimmer spell | a magic sparkle sound | سحر
click button | hit | Tick,Tap,Mechanisms | button click ui press | a button click | زرار
pop | hit | Tap,Crack,Domestic_sounds_and_home_sounds | +pop cork bottle plop | a cork popping out of a bottle | فلة,بوب
spray | hit | Hiss | spray aerosol can | a spray can | سبراي
soda can | hit | Hiss,Pour,Domestic_sounds_and_home_sounds | +can open soda beer coke fizz | opening a soda can | كانز بتتفتح
tape | hit | Packing_tape_and_duct_tape | tape | pulling packing tape | شريط لاصق
squeaky toy | hit | Squeak | +toy squeak rubber duck | a squeaky rubber toy | لعبة بتزمر
balloon pop | hit | Explosion,Shatter,Crack,Thump_and_thud | +balloon pop burst | a balloon popping | بالونة فرقعت
rocks fall | hit | Thump_and_thud,Crushing,Tools | +rock stone fall debris rubble | rocks and rubble falling | حجارة بتقع
crushing | hit | Crushing | crush can crunch | something being crushed | هرس
vacuum | bed | Domestic_sounds_and_home_sounds,Mechanisms | +vacuum cleaner hoover | a vacuum cleaner | مكنسة
fan | bed | Mechanical_fan | fan | a mechanical fan running | مروحة
sewing machine | bed | Mechanisms,Tools,Domestic_sounds_and_home_sounds | +sewing machine | a sewing machine | مكنة خياطة
skateboard | bed | Skateboard | skateboard roll | a skateboard rolling | سكيت
ball bounce | hit | Thump_and_thud,Tap,Run | +ball bounc basketball football tennis | a ball bouncing | كورة
punch hit | hit | Thump_and_thud,Slam,Human_group_actions,Hands | +punch hit slap fight face | a punch hitting someone | بوكس
slap face | hit | Clapping,Hands,Thump_and_thud,Human_group_actions | +slap face smack | a slap on the face | قلم على الوش
heart beat | bed | Thump_and_thud,Human_voice,Drum | +heart +beat | a heartbeat | دقات قلب
""".strip().splitlines()]
