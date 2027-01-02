// Phase-one PII redaction for text that is about to be sent to the LLM provider.
//
// Replaces personal identifiers with typed placeholders such as [PHONE] or
// [AADHAAR]. Legal references (section and article numbers, years, rupee
// amounts, ages, dates, case numbers and citations such as "AIR 1978 SC 597")
// are left intact. Only the outbound payload is redacted; the user's own text
// stays as typed in the browser.

// Verhoeff tables, used to validate Aadhaar numbers.
const VD = [
  [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
  [1, 2, 3, 4, 0, 6, 7, 8, 9, 5],
  [2, 3, 4, 0, 1, 7, 8, 9, 5, 6],
  [3, 4, 0, 1, 2, 8, 9, 5, 6, 7],
  [4, 0, 1, 2, 3, 9, 5, 6, 7, 8],
  [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
  [6, 5, 9, 8, 7, 1, 0, 4, 3, 2],
  [7, 6, 5, 9, 8, 2, 1, 0, 4, 3],
  [8, 7, 6, 5, 9, 3, 2, 1, 0, 4],
  [9, 8, 7, 6, 5, 4, 3, 2, 1, 0],
];
const VP = [
  [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
  [1, 5, 7, 6, 2, 8, 3, 0, 9, 4],
  [5, 8, 0, 3, 7, 9, 6, 1, 4, 2],
  [8, 9, 1, 6, 0, 4, 3, 5, 2, 7],
  [9, 4, 5, 3, 1, 2, 6, 8, 7, 0],
  [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
  [2, 7, 9, 3, 8, 0, 6, 4, 1, 5],
  [7, 0, 4, 6, 9, 1, 3, 2, 5, 8],
];

export function verhoeffValid(digits) {
  if (!/^\d+$/.test(digits)) return false;
  let c = 0;
  const reversed = digits.split("").reverse().map(Number);
  for (let i = 0; i < reversed.length; i++) c = VD[c][VP[i % 8][reversed[i]]];
  return c === 0;
}

export function luhnValid(digits) {
  if (!/^\d+$/.test(digits)) return false;
  let sum = 0;
  let double = false;
  for (let i = digits.length - 1; i >= 0; i--) {
    let n = Number(digits[i]);
    if (double) {
      n *= 2;
      if (n > 9) n -= 9;
    }
    sum += n;
    double = !double;
  }
  return sum % 10 === 0;
}

const digitsOf = (s) => s.replace(/\D/g, "");

// Words that can follow a name cue but are never a person's name.
const NOT_NAMES = new Set(
  (
    "a an the my your his her their our its this that these those not no very so also just " +
    "being been having going trying looking facing unable able entitled eligible accused " +
    "arrested detained charged convicted innocent guilty victim complainant petitioner " +
    "respondent appellant defendant plaintiff tenant landlord owner married unmarried " +
    "divorced separated widowed single pregnant employed unemployed student farmer worker " +
    "driver labourer woman man girl boy minor adult senior citizen indian hindu muslim " +
    "christian sikh sc st obc dalit poor homeless disabled transgender from in on at of " +
    "under over about against with without for by to and or but if when because since " +
    "after before now here there still already currently presently living staying residing " +
    "working studying suffering worried scared afraid confused unsure certain sure sorry " +
    "asking seeking wondering told threatened beaten cheated harassed abused assaulted " +
    "robbed fired terminated dismissed evicted denied refused forced made given paid owed " +
    "owed due legally lawfully wrongly falsely illegally detained kept held stuck trapped " +
    "in out of jail custody prison police court india kolkata delhi mumbai chennai bengal " +
    "bengali hindu law legal rights right case fir complaint notice summons bail divorce " +
    "property land house flat rent salary money loan bank insurance pension scheme " +
    "government police officer inspector constable judge lawyer advocate sir madam madame " +
    "justice honourable hon ble lord lady doctor dr please help kindly what why how who " +
    "whom whose which where can could should would will shall may might must do does did " +
    "is am are was were be have has had get got want need know think feel " +
    "one two three four five six seven eight nine ten first second third " +
    "years year yrs old age aged male female other ok okay yes fine good bad " +
    "husband wife father mother son daughter brother sister child children parents " +
    "family neighbour friend boss employer employee company shop " +
    "died passed away left went filed beat hit took gave sold bought cheated threatened abused assaulted harassed kicked slapped pushed locked threw abused assaulted demanded refused denied owes owed borrowed lent married died expired missing absconding arrested section article act code court supreme high district sessions magistrate " +
    "ipc bns bnss bsa crpc constitution " +
    "really actually only even still yet too than then them they we you he she it " +
    "someone anyone everyone nobody nothing something anything " +
    "writing written reading speaking talking calling messaging " +
    "planning intending supposed meant allowed permitted required obliged bound " +
    "liable responsible guilty " +
    "hindu muslim sikh jain buddhist parsi christian " +
    "bengal bihar odisha jharkhand assam punjab haryana rajasthan gujarat maharashtra " +
    "kerala karnataka telangana kashmir goa sikkim manipur meghalaya mizoram nagaland " +
    "tripura uttarakhand chhattisgarh"
  ).split(/\s+/),
);

const HONORIFIC = "(?:Mr|Mrs|Ms|Miss|Mx|Shri|Sri|Smt|Shrimati|Sushri|Kumari|Km|Dr|Adv|Advocate|Md|Mohd)\\.?";


// Business, product and website names are context, not personal identifiers.
const OBJECTS = new Set(
  (
    "startup start-up start-ups startups company company's business business's brand brand's " +
    "domain domain's website website's site webpage web app application's app's product product's " +
    "logo trademark trade-mark firm's shop's store store's organisation organisation's organization organization's " +
    "firm enterprise channel blog page project venture book song movie film school college university " +
    "scheme's city village street road country state file document event"
  ).split(/\s+/),
);

const EXTRA_NOT_NAMES =
  "taken available unavailable used using registered unregistered copied stolen occupied reserved booked " +
  "different same similar wrong incorrect correct spelled spelt misspelt misspelled listed mentioned " +
  "written printed shown displayed changed duplicate duplicated original famous common offensive " +
  "applicable important valid invalid known unknown public private unique popular protected trademarked " +
  "unfair ridiculous illegal theft fraud cheating copying founder cofounder co-founder unhappy happy " +
  "curious interested concerned worried frustrated new building searching starting regarding " +
  "relating concerning annoying sad angry upset shocked surprised disappointed helpless broke retired " +
  "self-employed freelance freelancer entrepreneur student graduating applying considering hoping " +
  "attempting receiving getting having launching creating running opening starting selling buying " +
  "refusing requesting complaining asking wanting needing startup start-up brand domain website app " +
  "product trademark existing free blocked spam harsh false true serious urgent genuine fake " +
  "acceptable unacceptable possible impossible difficult easy hard";
for (const w of EXTRA_NOT_NAMES.split(/\s+/)) NOT_NAMES.add(w);
for (const w of "है हैं हूँ हूं था थी थे ने को से में का की के और या पर कि मैं मेरा मेरी मेरे आप वह यह इस उस हम तुम नहीं जी".split(/\s+/)) NOT_NAMES.add(w);


// Phase-two name detection: curated common Indian first names & surnames (English + Devanagari)
// paired with strong false-positive guards so acts, courts, places, companies and brands stay intact.
const INDIAN_FIRST_NAMES = new Set(
  (
    "aarav aditya akash amit ananya anil anjali ankita ankur arjun arun ashish ashok ayush " +
    "bhavna chandan debapriya deepak devika divya gaurav geeta harsh harish hemant " +
    "jyoti kamal kapil kavita kiran komal krishna kunal lakshmi lalit madhav mamta manish " +
    "manoj meena meera mohan mohit mukesh narendra naveen neelam neha nikhil nilesh " +
    "nisha nitin pankaj parul pooja pradeep prakash pranav prashant pratibha praveen " +
    "preeti priya priyanka radha raghav rahul rajeev rajesh rajiv rakesh ramesh rashmi " +
    "ravi reena rekha rishabh ritu rohan rohit rupali sachin sagar sandeep sangeeta " +
    "sanjay sanjeev santosh sapna sarita saurabh seema shailesh shankar shashi shikha " +
    "shilpa shivam shreya shubham shweta siddharth sneha sonal sonia sourav subham " +
    "sudhir sujata suman sunil sunita suraj suresh sushma swapnil swati tanvi tarun " +
    "tushar umesh utkarsh vandana varun vijay vikas vikram vinay vineet vinod vipin " +
    "vishal vivek yash yogesh"
  ).split(/\s+/),
);

const INDIAN_SURNAMES = new Set(
  (
    "agarwal aggarwal ahmed ahmad ahuja ali ansari arora bajaj banerjee bano bansal " +
    "begum behera bhardwaj bhatia bhatt bhattacharya biswas bose chakraborty chatterjee " +
    "chaudhary chauhan chavan chopra choudhary das desai deshmukh dubey dutta dwivedi " +
    "ghosh gill goswami grewal gupta hegde hussain iyengar iyer jadhav jain joshi " +
    "kamat kapoor kaur khan khanna krishnan kulkarni kumar mahajan majumdar malhotra " +
    "malik mandal mathur mazumdar mehta menon mirza mishra mohanty mondal mukherjee " +
    "naidu nair nayak pandey patel pathak patil patnaik patra pawar pillai prasad " +
    "qureshi rajput rao rastogi reddy roy sahoo sandhu sarkar saxena sen sengupta " +
    "sethi shah shaikh sharma sheikh shetty shinde shukla sidhu singh sinha srivastava " +
    "subramanian thakur tiwari tripathi upadhyay verma yadav"
  ).split(/\s+/),
);

const DEVANAGARI_FIRST_NAMES = new Set([
  "राहुल", "प्रिया", "अमित", "सुरेश", "रमेश", "अंजलि", "रोहित", "सुनीता", "देबप्रिय",
  "राजेश", "दीपक", "पूजा", "संजय", "कविता", "विकास", "नेहा", "विजय", "मनीष", "अशोक",
  "राकेश", "सुनील", "अनिल", "मनोज", "पंकज", "विवेक", "संदीप", "निखिल", "अर्जुन",
  "किरण", "मीरा", "सीमा", "रीता", "गीता", "सीता", "लक्ष्मी", "सौरभ", "गौरव", "वरुण",
]);

const DEVANAGARI_SURNAMES = new Set([
  "शर्मा", "वर्मा", "गुप्ता", "अग्रवाल", "पटेल", "शाह", "मेहता", "जोशी", "कुलकर्णी",
  "पाटिल", "सिंह", "कुमार", "यादव", "मिश्रा", "तिवारी", "पांडे", "दुबे", "शुक्ला",
  "श्रीवास्तव", "चौधरी", "ठाकुर", "चौहान", "नायर", "मेनन", "अय्यर", "रेड्डी", "राव",
  "चटर्जी", "बनर्जी", "मुखर्जी", "दास", "घोष", "बोस", "सेन", "दत्ता", "रॉय", "सरकार",
  "खान", "अहमद", "हुसैन", "अली", "अंसारी", "कौर", "कपूर", "मल्होत्रा", "खन्ना", "चोपड़ा",
]);

// Words/phrases that must never be mistaken for a person's name.
const PROTECTED_CONTEXT_AFTER =
  /^(?:\s+(?:act|acts|code|court|high court|supreme court|bench|judgment|judgement|case|v\.?|vs\.?|versus|road|rd\.?|street|st\.?|marg|nagar|colony|park|chowk|lane|university|college|school|hospital|institute|bank|finance|finserv|allianz|auto|motors|insurance|limited|ltd\.?|pvt\.?|private|inc\.?|corp\.?|corporation|group|enterprises|industries|technologies|solutions|services|foundation|trust|scheme|yojana|prakalpa|mission|ministry|department|commission|board|authority|portal|india|airlines|airways))\b/i;

const PROTECTED_CONTEXT_BEFORE =
  /\b(?:act|section|article|order|rule|v\.?|vs\.?|versus|air|scc|mahatma|indira|rajiv|jawaharlal|swami|pradhan|mantri|atal|deendayal|shyama|shri ram|lord|saint|st\.?)\s*$/i;

const PROTECTED_BRANDS_PLACES = new Set(
  (
    "amazon flipkart swiggy zomato uber ola paytm phonepe google apple meta whatsapp " +
    "hdfc icici sbi axis kotak tata reliance jio airtel infosys wipro tcs maruti hyundai " +
    "indigo vistara spicejet irctc lic acko digit myntra meesho nykaa bigbasket blinkit " +
    "zepto rapido byju unacademy razorpay cred groww zerodha " +
    "india bharat delhi mumbai kolkata bengaluru bangalore chennai hyderabad pune jaipur " +
    "lucknow patna bhopal indore surat ahmedabad chandigarh guwahati kochi bhubaneswar " +
    "ranchi dehradun shimla srinagar noida gurugram gurgaon faridabad ghaziabad thane " +
    "nagpur nashik vadodara rajkot coimbatore madurai visakhapatnam vijayawada howrah " +
    "siliguri durgapur asansol bengal punjab gujarat rajasthan maharashtra karnataka " +
    "kerala odisha assam bihar jharkhand haryana telangana goa sikkim tripura manipur " +
    "meghalaya mizoram nagaland ladakh puducherry uttarakhand chhattisgarh " +
    "bharatiya nyaya sanhita nagrik suraksha sakshya adhiniyam constitution consumer " +
    "kesavananda bharati maneka gandhi vishaka puttaswamy singhal shah bano"
  ).split(/\s+/),
);

function normalizeIndianDigits(str) {
  return str.replace(/[\u0966-\u096F\u09E6-\u09EF]/g, (ch) => {
    const code = ch.charCodeAt(0);
    return String(code >= 0x09e6 ? code - 0x09e6 : code - 0x0966);
  });
}

function cleanName(word) {
  return word.replace(/[.'-]+$/, "").toLowerCase();
}

function isNameWord(word, { capitalised }) {
  const w = cleanName(word);
  if (w.length < 2 && !/^[A-Z]\.?$/.test(word)) return false;
  if (NOT_NAMES.has(w) && !/^[A-Z]\.?$/.test(word)) return false;
  if (/^\d/.test(word)) return false;
  if (capitalised && !/^[A-Z\u0900-\u09FF]/.test(word)) return false;
  return true;
}

function redactNames(text, found) {
  // Strong cues: the following words are a name unless they are stop words.
  const strong =
    /\b(my name is|my name's|name is|myself|i am called|my (?:husband|wife|father|mother|son|daughter|brother|sister|friend|neighbou?r|boss|landlord|employer|uncle|aunt)(?:'s)?(?: name)?(?: is)?|mere (?:pati|pita|bhai|dost)|meri (?:patni|maa|behen)|named)\s+/gi;
  const devStrong = /(?:मेरा नाम|मेरे पति|मेरी पत्नी|मेरे पिता|मेरी माँ|मेरे भाई|मेरे दोस्त|श्री|श्रीमती|सुश्री|डॉ\.?|एडवोकेट)\s+/gu;
  // Weak cue: "I am X" / "I'm X" / "this is X" only when X is capitalised.
  const weak = /\b(I am|I'm|Im|This is|mera naam|amar naam)\s+/g;
  const honor =
    new RegExp("\\b(" + HONORIFIC + ")\\s+", "g");

  const spans = [];
  const scan = (re, mode) => {
    for (const m of text.matchAll(re)) {
      const start = m.index + m[0].length;
      const cue = m[0].trim().toLowerCase();
      if (cue === "name is" || cue === "named" || cue === "my name is") {
        const before = text.slice(0, m.index);
        const previous = before.match(/([A-Za-z'’-]+)[\s-]+$/)?.[1]?.toLowerCase();
        if (cue !== "my name is" && previous && (OBJECTS.has(previous) || OBJECTS.has(previous.replace(/['’]s$/, ""))))
          continue;
      }
      // Do not start inside an already replaced span.
      const rest = text.slice(start);
      // A weak introduction followed by a description of a business or website.
      if (
        mode === "weak" &&
        /^(?:i am|i'm|im|this is)$/.test(cue) &&
        /^(?:[A-Za-z][\w-]*)(?:\s+[A-Z][\w-]*){0,2}(?:\s*,\s*|\s+(?:is|as)\s+|\s+[-–]\s+)(?:(?:my|our|the|a|an)\s+)?(?:startup|start-up|brand|company|business|domain|website|app|product|logo|trademark)\b/i.test(rest)
      )
        continue;
      const tokens = rest.split(/\s+/).slice(0, 4);
      if (!tokens.length || !tokens[0]) continue;
      const picked = [];
      for (const raw of tokens) {
        if (picked.length >= 3) break;
        const word = raw.replace(/[,;:?!()"']+$/, "").replace(/^["'(]+/, "");
        if (!word) break;
        if (!/^[A-Za-z\u0900-\u097F\u0980-\u09FF]/.test(word)) break;
        // Domains and CamelCase brand names are not personal names.
        if (/^[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}(?:[/:?#].*)?$/.test(word) && !/^(?:md|mohd|kr|km)\.$/i.test(word)) break;
        if (/^https?:|^www\./i.test(word)) break;
        if (mode === "weak" && /^[A-Z][a-z]+[A-Z]{2,}$/.test(word)) break;
        const cap = mode === "strong" ? false : true;
        if (!isNameWord(word, { capitalised: cap })) break;
        // Initials like "K." are fine; all-caps legal abbreviations are not names.
        if (/^[A-Z]{2,}$/.test(word) && word.length <= 5) break;
        picked.push(word);
        if (/[,;:?!]$/.test(raw) || (/\.$/.test(raw) && word.length > 1 && !/^(?:md|mohd|kr|km)\.?$/i.test(word) && !/^[A-Z]\.$/.test(word))) break;
      }
      if (!picked.length) continue;
      // Find exact end offset of the last picked word.
      let end = start;
      for (const w of picked) {
        const at = text.indexOf(w, end);
        end = at + w.length;
      }
      spans.push([start, end]);
    }
  };
  scan(strong, "strong");
  scan(weak, "weak");
  scan(honor, "honor");
  scan(devStrong, "strong");

  // Phase-two standalone Indian full-name detection (e.g. "Rahul Sharma", "Meera Nair", "राहुल शर्मा").
  const pairRe = /\b([A-Z][a-z]{2,18})\s+([A-Z][a-z]{2,18})\b/g;
  for (const m of text.matchAll(pairRe)) {
    const start = m.index;
    const end = start + m[0].length;
    if (spans.some(([s, e]) => start < e && end > s)) continue;
    const first = m[1].toLowerCase();
    const second = m[2].toLowerCase();
    if (PROTECTED_BRANDS_PLACES.has(first) || PROTECTED_BRANDS_PLACES.has(second)) continue;
    if (NOT_NAMES.has(first) || NOT_NAMES.has(second)) continue;
    const isKnownPair =
      (INDIAN_FIRST_NAMES.has(first) && INDIAN_SURNAMES.has(second)) ||
      (INDIAN_FIRST_NAMES.has(first) && /^[A-Z][a-z]{2,}$/.test(m[2]) && !OBJECTS.has(second)) ||
      (INDIAN_SURNAMES.has(second) && /^[A-Z][a-z]{2,}$/.test(m[1]) && !OBJECTS.has(first));
    if (!isKnownPair) continue;
    const before = text.slice(Math.max(0, start - 30), start);
    const after = text.slice(end, end + 35);
    if (PROTECTED_CONTEXT_BEFORE.test(before) || PROTECTED_CONTEXT_AFTER.test(after)) continue;
    spans.push([start, end]);
  }

  // Standalone Devanagari full-name pairs (First + Surname).
  const devPairRe = /([\u0900-\u097F]{2,20})\s+([\u0900-\u097F]{2,20})/gu;
  for (const m of text.matchAll(devPairRe)) {
    const start = m.index;
    const end = start + m[0].length;
    if (spans.some(([s, e]) => start < e && end > s)) continue;
    if (DEVANAGARI_FIRST_NAMES.has(m[1]) && DEVANAGARI_SURNAMES.has(m[2])) {
      spans.push([start, end]);
    }
  }

  if (!spans.length) return text;
  spans.sort((a, b) => a[0] - b[0]);
  let out = "";
  let pos = 0;
  for (const [s, e] of spans) {
    if (s < pos) continue;
    out += text.slice(pos, s) + "[NAME]";
    pos = e;
    found.add("NAME");
  }
  return out + text.slice(pos);
}

// Applies a regex; replacement may return null to leave the match unchanged.
function apply(text, re, fn) {
  return text.replace(re, (...args) => {
    const match = args[0];
    const result = fn(match, args);
    return result === null || result === undefined ? match : result;
  });
}

export function redactPII(input) {
  const found = new Set();
  if (typeof input !== "string" || !input) return { text: input ?? "", redacted: false, types: [] };
  let text = input;
  const mark = (type, replacement) => {
    found.add(type);
    return replacement;
  };

  // Bare domains and website homepages are kept: they often name a business.
  // Paths, queries, fragments and embedded credentials can identify a person
  // (profile pages, shared documents, access tokens), so those URLs stay hidden.
  text = apply(text, /\bhttps?:\/\/[^\s<>"']+|\bwww\.[^\s<>"']+/gi, (m) => {
    const url = m.replace(/[.,;:!?)\]}]+$/, "");
    const rest = url.replace(/^https?:\/\//i, "");
    const homepage = /^[\p{L}\p{N}.-]+(?::\d+)?\/?$/u.test(rest);
    return homepage ? null : mark("URL", "[URL]");
  });

  // Email addresses.
  text = apply(
    text,
    /[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}/g,
    () => mark("EMAIL", "[EMAIL]"),
  );

  // UPI IDs: handle@psp, where the PSP has no dot (emails were removed above).
  text = apply(
    text,
    /(?<![\w.])[A-Za-z0-9.\-_]{2,}@[A-Za-z][A-Za-z0-9]{1,30}\b(?!\.[A-Za-z])/g,
    (m) => (/^\d+$/.test(m.split("@")[0]) || /[a-z]/i.test(m) ? mark("UPI", "[UPI]") : null),
  );

  // PAN: AAAAA9999A.
  text = apply(text, /\b[A-Z]{5}[0-9]{4}[A-Z]\b/gi, (m) =>
    /[A-Z]/.test(m) && m === m.toUpperCase() || /^[A-Za-z]{5}\d{4}[A-Za-z]$/.test(m)
      ? mark("PAN", "[PAN]")
      : null,
  );

  // IFSC: four letters, 0, six alphanumerics.
  text = apply(text, /\b[A-Z]{4}0[A-Z0-9]{6}\b/gi, (m) =>
    m === m.toUpperCase() ? mark("IFSC", "[IFSC]") : null,
  );

  // Driving licence: SS RR YYYY NNNNNNN, e.g. WB-01 2011 0012345 or MH1220110012345.
  text = apply(
    text,
    /\b[A-Z]{2}[-\s]?\d{2}[-\s]?(?:19|20)\d{2}[-\s]?\d{7}\b/gi,
    () => mark("DL", "[DL]"),
  );

  // Vehicle registration: SS DD LL NNNN, e.g. WB 02 AB 1234, DL-3C-AB-1234, and BH series 22 BH 1234 AA.
  text = apply(
    text,
    /\b(?:[A-Z]{2}[-\s]?\d{1,2}[A-Z]?[-\s]?[A-Z]{1,3}[-\s]?\d{4}|\d{2}[-\s]?BH[-\s]?\d{4}[-\s]?[A-Z]{1,2})\b/g,
    (m) => (/[A-Z]/.test(m) ? mark("VEHICLE", "[VEHICLE]") : null),
  );

  // Voter ID (EPIC): three letters and seven digits.
  text = apply(text, /\b[A-Z]{3}[0-9]{7}\b/g, () => mark("VOTER_ID", "[VOTER_ID]"));

  // Passport: one letter followed by seven digits, often written with a cue.
  text = apply(
    text,
    /\b(?:passport(?:\s+(?:no\.?|number))?\s*[:#-]?\s*)?[A-PR-WY][0-9]{7}\b/gi,
    (m) => {
      const id = m.match(/[A-Za-z][0-9]{7}$/)[0];
      if (id !== id.toUpperCase() && !/passport/i.test(m)) return null;
      return mark("PASSPORT", m.slice(0, m.length - id.length) + "[PASSPORT]");
    },
  );

  // Card numbers: 13-19 digits, optionally grouped, passing Luhn.
  text = apply(text, /(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)/g, (m) => {
    const d = digitsOf(m);
    if (d.length < 13 || d.length > 19) return null;
    return luhnValid(d) ? mark("CARD", "[CARD]") : null;
  });

  // Bank account numbers: only with an account cue, 9-18 digits. Runs before
  // Aadhaar so a spaced account number is not split into an Aadhaar-like group.
  text = apply(
    text,
    /\b((?:bank\s+)?(?:a\/c|acct\.?|account)(?:\s*(?:no\.?|number|num\.?|#))?\s*[:#-]?\s*)(\d(?:[\s-]?\d){8,17})(?!\d)/gi,
    (m, args) => mark("ACCOUNT", args[1] + "[ACCOUNT]"),
  );
  // A bare 12-digit run that failed the Aadhaar check, or other 9-18 digit runs,
  // next to "bank" wording.
  text = apply(
    text,
    /\b(bank\s+(?:details\s+)?)(\d{9,18})(?!\d)/gi,
    (m, args) => mark("ACCOUNT", args[1] + "[ACCOUNT]"),
  );


  // Aadhaar: 12 digits, optionally 4-4-4. Grouped form is redacted outright;
  // a bare 12-digit run must pass Verhoeff or follow an Aadhaar cue.
  text = apply(
    text,
    /(?<![\d\[])(\d{4})([\s-]?)(\d{4})\2(\d{4})(?!\d)/g,
    (m, args) => {
      const d = digitsOf(m);
      const grouped = Boolean(args[2]);
      const before = text.slice(Math.max(0, args[args.length - 2] - 24), args[args.length - 2]);
      const cue = /(?:aadhaa?r|uidai|uid)\s*(?:no\.?|number|card)?\s*[:#-]?\s*$/i.test(before);
      if (grouped || cue || (verhoeffValid(d) && /^[2-9]/.test(d))) return mark("AADHAAR", "[AADHAAR]");
      return null;
    },
  );

  // Devanagari and Bengali numeral Aadhaar (12 digits) and Indian phone numbers (10 digits starting 6-9).
  text = apply(
    text,
    /(?<![\u0966-\u096F\u09E6-\u09EF\d])(?:[\u0966-\u096F]{4}[\s-]?[\u0966-\u096F]{4}[\s-]?[\u0966-\u096F]{4}|[\u09E6-\u09EF]{4}[\s-]?[\u09E6-\u09EF]{4}[\s-]?[\u09E6-\u09EF]{4})(?![\u0966-\u096F\u09E6-\u09EF\d])/gu,
    (m) => {
      const d = digitsOf(normalizeIndianDigits(m));
      return d.length === 12 && /^[2-9]/.test(d) ? mark("AADHAAR", "[AADHAAR]") : null;
    },
  );
  text = apply(
    text,
    /(?<![\u0966-\u096F\u09E6-\u09EF\d])(?:[\u096C-\u096F][\u0966-\u096F]{2}[\s-]?[\u0966-\u096F]{3}[\s-]?[\u0966-\u096F]{4}|[\u09EC-\u09EF][\u09E6-\u09EF]{2}[\s-]?[\u09E6-\u09EF]{3}[\s-]?[\u09E6-\u09EF]{4})(?![\u0966-\u096F\u09E6-\u09EF\d])/gu,
    (m) => {
      const d = digitsOf(normalizeIndianDigits(m));
      return d.length === 10 && /^[6-9]/.test(d) ? mark("PHONE", "[PHONE]") : null;
    },
  );

  // Indian phone numbers: 10 digits starting 6-9, optional +91 / 91 / 0 prefix,
  // optional spaces or dashes, also 5-5 grouping.
  text = apply(
    text,
    /(?<![\d\w])(?:(?:\+|00)?91[\s-]?|0)?[6-9]\d{2}[\s-]?\d{3}[\s-]?\d{4}(?!\d)|(?<![\d\w])(?:(?:\+|00)?91[\s-]?|0)?[6-9]\d{4}[\s-]?\d{5}(?!\d)/g,
    () => mark("PHONE", "[PHONE]"),
  );
  // Landlines with STD code: 0XX-XXXXXXXX, 033 2234 5678 or +91 33 2234 5678.
  text = apply(
    text,
    /(?<![\d\w])(?:\+91[\s-]?|0)\d{2,4}[\s-]\d{3,4}[\s-]?\d{4}(?!\d)/g,
    (m) => {
      const d = digitsOf(m);
      return d.length >= 10 && d.length <= 13 ? mark("PHONE", "[PHONE]") : null;
    },
  );

  // Pincodes next to an address.
  text = apply(text, /(?<!\d)[1-9]\d{2}\s?\d{3}(?!\d)/g, (m, args) => {
    const at = args[args.length - 2];
    const window = text.slice(Math.max(0, at - 60), at) + " " + text.slice(at + m.length, at + m.length + 30);
    const cue =
      /\b(?:pin\s*code|pincode|pin|address|addr|residing|resident|lives?|living|staying|street|road|lane|nagar|colony|sector|village|vill\.?|district|dist\.?|po|p\.o\.|near|flat|house|h\.no|para|gali|marg|chowk|west bengal|kolkata|delhi|mumbai|chennai|bengaluru|bangalore|hyderabad|pune)\b/i;
    const before = text.slice(Math.max(0, at - 12), at);
    if (/\b(?:pin\s*code|pincode|pin)\s*[:#-]?\s*$/i.test(before)) return mark("PINCODE", "[PINCODE]");
    if (/\b(?:section|sec\.?|s\.|article|art\.?|rs\.?|inr|₹|no\.?)\s*$/i.test(before)) return null;
    return cue.test(window) ? mark("PINCODE", "[PINCODE]") : null;
  });

  text = redactNames(text, found);

  return { text, redacted: found.size > 0, types: [...found].sort() };
}

// Convenience for call sites that only need the cleaned text.
export function redactText(text) {
  return redactPII(text).text;
}
