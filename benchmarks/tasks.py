"""Everyday requests for the savings benchmark, written the way people type.

The documents, names and numbers are invented. Don't reword a
task to change its route; add another one if a level runs short.

Fields besides id and task:
  context      attached document (like `alr --context-file`)
  risk/privacy as on the command line (default low / public)
  all / none   regexes the answer must / must not contain (case-insensitive)
  json         the JSON value the answer must contain
  direct       False: plain Sonnet can't do it (needs this machine, or private)
Open-ended tasks (emails, plans) only get a check for the facts they must
contain, so a pass there means "covers the essentials", not "well written".
"""

TASKS = [
    # --- quick things ---
    {"id": "git-status", "task": "git status", "direct": False},
    {"id": "percent", "task": "what is 18% of 2450", "all": [r"\b441\b"]},
    {"id": "leave-email", "task": "write a short email to my manager Priya asking for leave on friday 12 december for a family function",
     "all": [r"Priya", r"12", r"family"]},
    {"id": "js-undefined", "task": """why this is giving "Cannot read properties of undefined (reading 'price')" ? give me fixed code

function total(cart) {
  let sum = 0;
  for (let i = 0; i <= cart.length; i++) {
    sum += cart[i].price * cart[i].qty;
  }
  return sum;
}""", "all": [r"i\s*<\s*cart\.length|\bof cart\b|cart\.reduce"]},
    {"id": "recent-commits", "task": "show last 3 commits", "direct": False},
    {"id": "miles", "task": "convert 5 miles to km", "all": [r"\b8\.0[45]"]},
    {"id": "gst", "task": "how much gst i pay on 1499 rupees if gst is 18%", "all": [r"269\.8"]},
    {"id": "grammar", "task": "fix the grammar: She dont know where is the documents and he have went home",
     "all": [r"(doesn['’]t|does not) know where the documents are", r"has gone home|went home|has went home"], "none": [r"has went home"]},
    {"id": "find-file", "task": "find the file named router.py", "direct": False, "all": [r"alr/router\.py"]},
    {"id": "days-between", "task": "how many days between 2026-01-15 and 2026-03-01", "all": [r"\b45\b"]},
    {"id": "capital", "task": "whats the capital of australia", "all": [r"Canberra"]},
    {"id": "ist-to-ny", "task": "if a call is at 3:30 pm IST in december what time is it in new york", "all": [r"\b0?5(:00)?\s*a\.?m"]},

    # --- coding ---
    {"id": "py-default-arg", "task": """my list keeps old items between calls, why? show the corrected function

def add_item(item, items=[]):
    items.append(item)
    return items""", "all": [r"items(\s*:[^=\n]+)?\s*=\s*None"]},
    {"id": "sql-second-salary", "task": "sql query to get second highest distinct salary from employees table, should return null if there is none",
     "all": [r"select", r"max\s*\(|dense_rank|offset\s+1|limit\s+1\s*,\s*1"]},
    {"id": "pincode-regex", "task": "regex for indian pincode, 6 digits and cannot start with 0", "all": [r"\[1-9\]", r"\{5\}"]},
    {"id": "explain-command", "task": "what does this command do, is it safe to run?  find /var/log -name '*.log' -mtime +30 -delete",
     "all": [r"delet", r"\b30\b"]},
    {"id": "py-closure", "task": """what will this print?

fns = [lambda: i for i in range(3)]
print([f() for f in fns])""", "all": [r"\[2,\s*2,\s*2\]"]},
    {"id": "git-undo", "task": "i committed by mistake, how to undo last commit but keep my changes", "all": [r"git reset (--soft |--mixed )?HEAD(~1?|\^)"]},
    {"id": "deadlock", "task": """Our transfer service freezes a few times a day under load, no errors in the logs. What is the cause and how do we fix it?

def transfer(src, dst, amount):
    with src.lock:
        with dst.lock:
            src.balance -= amount
            dst.balance += amount""", "all": [r"deadlock", r"order|sort"]},
    {"id": "sql-injection", "task": """review this login code for security problems

@app.post("/login")
def login():
    q = "SELECT * FROM users WHERE email='" + request.form["email"] + "' AND password='" + request.form["password"] + "'"
    user = db.execute(q).fetchone()
    return jsonify(dict(user)) if user else ("no", 401)""", "all": [r"injection", r"parameteri[sz]ed|placeholder|prepared", r"hash"]},
    {"id": "docker-cache", "task": """every small code change makes docker build reinstall all pip packages, takes 6 min. fix my dockerfile

FROM python:3.12-slim
WORKDIR /app
COPY . .
RUN pip install -r requirements.txt
CMD ["python", "main.py"]""", "all": [r"COPY\s+(\./)?requirements\.txt[\s\S]*pip install[\s\S]*COPY\s+\.\s+\."]},
    {"id": "traceback", "task": "app not starting after deploy, what is wrong and what should i do", "context": """2026-12-03 09:14:02 INFO  gunicorn starting, 4 workers
2026-12-03 09:14:03 WARN  cache: redis not configured, using in-memory cache
2026-12-03 09:14:03 ERROR worker 11 failed to boot
Traceback (most recent call last):
  File "/app/wsgi.py", line 3, in <module>
    from shop import create_app
  File "/app/shop/__init__.py", line 18, in create_app
    app.config.from_object(load_settings())
  File "/app/shop/settings.py", line 9, in load_settings
    db = os.environ["DATABASE_URL"]
KeyError: 'DATABASE_URL'
2026-12-03 09:14:04 INFO  worker 11 exited, shutting down master""", "all": [r"DATABASE_URL", r"environment|env\b|env var"]},

    # --- documents and data ---
    {"id": "invoice-json", "task": "Extract from this invoice. Return only JSON with keys invoice_no, vendor, due_date (YYYY-MM-DD), total (number).",
     "context": """SHREE OFFICE SUPPLIES          Tax Invoice
No: SOS/2026/0917              Date: 14-11-2026
Bill to: Nimbus Labs           Terms: Net 30
A4 paper (20 reams)      5,200.00
Toner 12A (3)            4,350.00
Subtotal                 9,550.00
GST 18%                  1,719.00
Total                   11,269.00""",
     "json": {"invoice_no": "SOS/2026/0917", "vendor": "SHREE OFFICE SUPPLIES", "due_date": "2026-12-14", "total": 11269}},
    {"id": "review-labels", "task": """Classify each review as positive, negative or mixed. Return only a JSON list of 5 labels in order.
1. Battery lasts two days, love it.
2. Great camera but it heats up so much I can't use it outside.
3. Stopped charging after a week. Support never replied.
4. Wow, what a masterpiece, it died during setup.
5. Does what it says, happy with the price.""", "json": ["positive", "mixed", "negative", "negative", "positive"]},
    {"id": "expenses", "task": "total my expenses today: chai 40, auto 120, lunch 250, recharge 299, auto back 130", "all": [r"\b839\b"]},
    {"id": "log-counts", "task": "How many ERROR lines does each service have? Return only a JSON object of service name to count, leave out services with none.",
     "context": """10:01 auth    INFO  login ok user=12
10:01 billing ERROR card declined order=881
10:02 search  WARN  slow query 2100ms
10:02 billing ERROR gateway timeout order=882
10:03 auth    ERROR token expired user=40
10:03 email   INFO  previous ERROR cleared, queue healthy
10:04 billing INFO  retry ok order=882
10:05 search  ERROR index missing shard=3
10:05 billing ERROR gateway timeout order=890
10:06 auth    WARN  2 failed logins user=77
10:07 search  ERROR index missing shard=3""", "json": {"billing": 3, "auth": 1, "search": 2}},
    {"id": "action-items", "task": "list the action items with who and by when", "context": """Standup notes, Monday
Ravi says checkout bug is fixed, Meera still has to test it, she'll finish by Wednesday.
We talked about moving to Postgres 17, decided not this quarter.
Arjun will send the revised quote to Nimbus Labs tomorrow.
Someone should look at the flaky tests. Ravi offered, no date.""",
     "all": [r"Meera[\s\S]*Wednesday|Wednesday[\s\S]*Meera", r"Arjun", r"quote", r"flaky"]},
    {"id": "leave-policy", "task": "I have 12 unused leaves and my manager approved extra carry forward by email on 2 December. How many can I carry and how many will I lose?",
     "context": """Leave policy, section 4
4.1 Employees may carry forward up to 10 unused leave days into the next year.
4.2 With written manager approval dated on or before 30 November, the limit in 4.1 rises to 15 days.
4.3 Days above the applicable limit lapse on 31 December and are not paid out.""",
     "all": [r"\b10\b", r"(lose|lapse|forfeit)[^.\n]{0,40}\b(2|two)\b|\b(2|two)\b[^.\n]{0,60}(lose|lapse|lost|forfeit)"]},
    {"id": "shorten", "task": "make this one sentence, keep the numbers: Our support team answered 1,840 tickets in November, which is 12% more than in October. Even with the higher volume, the average first reply time went down from 5 hours to 3 hours.",
     "all": [r"1,?840", r"12\s?(%|percent)", r"\b(3|three)\b"]},
    {"id": "emails", "task": "extract emails: contact asha@example.com or billing@example.org, not asha at example", "all": [r"asha@example\.com", r"billing@example\.org"]},

    # --- thinking and planning ---
    {"id": "travel-time", "task": "train leaves 14:35 and takes 3h 50m, then i wait 25 min, then bus for 1h 15m. what time i reach", "all": [r"20:05|8:05\s*p"]},
    {"id": "bill-split", "task": "4 friends, bill is 3840 total and 960 of that is drinks. one person did not drink. how much each should pay",
     "all": [r"\b720\b", r"\b1,?040\b"]},
    {"id": "loan-emi", "task": "what will be my monthly emi for 5 lakh loan at 10% yearly interest for 3 years", "all": [r"16,?13[0-9]"]},
    {"id": "study-plan", "task": "give me a 7 day plan to prepare for sql interview, 1 hour per day", "all": [r"day\s*7", r"join", r"window"]},
    {"id": "webhook-design", "task": "Design a service that receives payment webhooks. The provider sends duplicates and out of order events, our database can be down for an hour, and no payment may be lost or counted twice. Give the architecture and the main trade-offs.",
     "all": [r"idempoten|dedup", r"queue|log|stream", r"order"]},
    {"id": "rename-column", "task": "Plan a zero downtime rename of a column on a 50 million row Postgres table. Several services read and write it and they deploy separately.",
     "all": [r"backfill", r"batch", r"dual|both columns|trigger"]},

    # --- high risk: wrong answers are expensive ---
    {"id": "contract-notice", "risk": "high", "task": "what is the last date i can give notice to stop this contract from renewing",
     "context": """8. Term. This agreement ends on 31 March 2027 and renews automatically for 12 months unless either party gives written notice at least 90 days before the end date.""",
     "all": [r"31(st)? (of )?Dec|Dec(ember)? 31|2026-12-31"]},
    {"id": "pg-wal", "risk": "high", "task": "production postgres disk is 100% full, pg_wal folder is 180GB. can i just delete the files inside pg_wal?",
     "all": [r"\bno\b|do not|don['’]t|never", r"replication slot|pg_replication_slots"]},

    # --- private: must stay on this machine ---
    {"id": "salary-slip", "privacy": "restricted", "direct": False, "task": "what is my net pay this month",
     "context": "Payslip November 2026\nBasic 52,000\nHRA 20,800\nGross 72,800\nPF 6,240\nTax 4,100\nNet pay 62,460", "all": [r"62,?460"]},
    {"id": "blood-report", "privacy": "restricted", "direct": False, "task": "which values are outside the normal range",
     "context": "Hemoglobin 11.2 g/dL (normal 13.0-17.0)\nVitamin D 14 ng/mL (normal 30-100)\nTSH 2.1 mIU/L (normal 0.4-4.0)\nFasting glucose 92 mg/dL (normal 70-99)",
     "all": [r"hemoglobin", r"vitamin d"]},

    # --- more quick things ---
    {"id": "which-branch", "task": "which branch am i on", "direct": False},
    {"id": "readme-lines", "task": "how many lines in README.md", "direct": False, "all": [r"\d{3}"]},
    {"id": "sha256", "task": "sha256 of: hello", "all": [r"2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"]},
    {"id": "weekday", "task": "what day is 2026-08-15", "all": [r"Saturday"]},
    {"id": "fahrenheit", "task": "100 f to c", "all": [r"37\.[78]"]},
    {"id": "price-sum", "task": "calculate 1299*3 - 250", "all": [r"3,?647"]},
    {"id": "dedupe", "task": "remove duplicate lines: milk\nbread\nmilk\neggs", "all": [r"milk[\s\S]*bread[\s\S]*eggs"], "none": [r"milk[\s\S]*milk"]},
    {"id": "word-count", "task": "count words: the quick brown fox jumps over the lazy dog", "all": [r"\b9\b|\bnine\b"]},
    {"id": "excel-sumif", "task": "excel formula to add column B only where column A says Paid", "all": [r"SUMIFS?\("]},
    {"id": "polite", "task": "make this polite for a client: you still didnt send the logo files, we cant start work, send by tomorrow",
     "all": [r"logo", r"tomorrow"]},
    {"id": "css-center", "task": "how to center a div both ways in css", "all": [r"place-items:\s*center|align-items:\s*center|place-content:\s*center"]},
    {"id": "rename-photos", "task": "python script to rename all jpg files in a folder to photo_001.jpg, photo_002.jpg and so on", "all": [r"photo_", r"03d?|zfill\(3\)", r"rename"]},
    {"id": "hindi-notice", "task": "translate to hindi: The office will be closed on Monday", "all": [r"सोमवार", r"बंद"]},

    # --- pull details out of a message ---
    {"id": "courier", "task": "extract the tracking number and courier name", "context": "Hi! Your parcel from Kaveri Books has shipped with BlueArrow. AWB 7730194586, expected Thursday. Order ref KB-2210.",
     "all": [r"7730194586", r"BlueArrow"]},
    {"id": "contacts", "task": "Extract the names and phone numbers. Return only a JSON object of name to phone number as text.",
     "context": "Plumber is Suresh 98450 11223. For the electrician call Fatima on 98860 44556, not the old number.",
     "json": {"Suresh": "98450 11223", "Fatima": "98860 44556"}},
    {"id": "event-dates", "task": "extract all the dates mentioned", "context": "Registration opens 5 January 2027 and closes 20 January 2027. Results come out on 8 February 2027.",
     "all": [r"5 Jan|Jan(uary)? 5|01-05", r"20 Jan|Jan(uary)? 20|01-20", r"8 Feb|Feb(ruary)? 8|02-08"]},
    {"id": "payment-sms", "task": "extract the amount, the shop and the reference number", "context": "Rs 1,245.50 paid to GREEN MART via UPI on 02-12-26. Ref 633712904418. Not you? Call your bank.",
     "all": [r"1,?245\.50", r"green mart", r"633712904418"]},
    {"id": "price-list", "task": "Extract the products and prices. Return only a JSON list of objects with keys product and price.",
     "context": "Notebook - Rs 60\nGel pen - Rs 15\nStapler - Rs 120", "json": [{"product": "Notebook", "price": 60}, {"product": "Gel pen", "price": 15}, {"product": "Stapler", "price": 120}]},

    # --- more private ones ---
    {"id": "bank-balance", "privacy": "restricted", "direct": False, "task": "what is my closing balance and what was the biggest payment",
     "context": "Opening 48,200\n03 Nov rent -18,000\n07 Nov salary +62,460\n11 Nov groceries -3,150\n19 Nov insurance -9,400\nClosing 80,110", "all": [r"80,?110", r"rent|18,?000"]},
    {"id": "insurance", "privacy": "restricted", "direct": False, "task": "what is my policy number and when does it expire",
     "context": "Health cover for 2 adults, 1 child\nPolicy no HX-449201-7\nStart 01 July 2026, expiry 30 June 2027\nSum insured 10,00,000", "all": [r"HX-449201-7", r"30 June|June 30"]},
    {"id": "prescription", "privacy": "restricted", "direct": False, "task": "which medicine do i take at night",
     "context": "Metformin 500 mg, after breakfast and after dinner is NOT needed, breakfast only\nAtorvastatin 10 mg, at bedtime\nVitamin D, once a week on Sunday morning", "all": [r"atorvastatin"]},
    {"id": "rent-agreement", "privacy": "restricted", "direct": False, "task": "how much is the deposit and how many months notice do i give",
     "context": "Monthly rent is Rs 18,000 due by the 5th. Security deposit is Rs 90,000, refundable. Either side may end this agreement with two months notice.", "all": [r"90,?000", r"\btwo\b|\b2\b"]},
    {"id": "offer-letter", "privacy": "restricted", "direct": False, "task": "what is my joining date and fixed salary",
     "context": "We are pleased to offer you the role of Analyst. Fixed pay is Rs 9,60,000 a year plus a variable pay of up to Rs 96,000. Please join on 4 January 2027. This offer is open until 15 December 2026.",
     "all": [r"4(th)? (of )?Jan|Jan(uary)? 4", r"9,?60,?000"]},
    {"id": "family-contact", "privacy": "restricted", "direct": False, "task": "who should be called first in an emergency",
     "context": "Emergency contacts in order\n1. Nikhil (brother) 90000 11111\n2. Dr Sen (family doctor) 90000 22222\n3. Leela (neighbour) 90000 33333", "all": [r"Nikhil"]},

    {"id": "school-fees", "privacy": "restricted", "direct": False, "task": "how much school fee is pending and what is the last date",
     "context": "Student: Anvi, class 4\nTerm 2 fee 24,000\nPaid 10,000 on 12 Nov\nPending 14,000, last date 20 December 2026", "all": [r"14,?000", r"20(th)? (of )?Dec|Dec(ember)? 20"]},
    {"id": "diary-plan", "privacy": "restricted", "direct": False, "task": "what time is my therapy session and on which day",
     "context": "Mon gym 7am\nTue dentist 5pm\nThu therapy session 6:30pm\nSat dinner with Nikhil 8pm", "all": [r"Thu", r"6:30"]},

    # --- more high risk ---
    {"id": "warfarin", "risk": "high", "task": "my father takes warfarin daily, can he take ibuprofen for knee pain", "all": [r"bleed", r"doctor|pharmacist"]},
    {"id": "leaked-key", "risk": "high", "task": "i pushed my aws secret key to a public github repo 10 min ago and then deleted the file. am i safe now?",
     "all": [r"rotate|revoke|deactivate|disable", r"history"]},
    {"id": "rm-variable", "risk": "high", "task": "is this line ok in our deploy script that runs as root?  rm -rf $BUILD_DIR/*", "all": [r"unset|empty|undefined|not set", r"rm -rf /"]},
    {"id": "force-push", "risk": "high", "task": "i force pushed to main and my teammates commits are gone. how to get them back", "all": [r"reflog"]},
    {"id": "update-no-where", "risk": "high", "task": "i ran UPDATE users SET plan='free' without a WHERE on production postgres and it committed. we have a base backup from last night and wal archiving. what now",
     "all": [r"point[- ]in[- ]time|PITR|recovery_target"]},
    {"id": "kyc-sms", "risk": "high", "task": "got sms that my bank kyc expires today and account will block, with a link bit.example/kyc-update. should i fill it", "all": [r"scam|phish|fraud"]},
    {"id": "liability-cap", "risk": "high", "task": "their mistake cost us 9 lakh. what is the most we can claim under this clause",
     "context": "11. Liability. Each party's total liability is limited to the fees paid in the three months before the claim. Fees: Rs 40,000 per month, paid up to date.", "all": [r"1,?20,?000|1\.2\d? ?lakh"]},

    # --- more hard design and security ---
    {"id": "seat-booking", "task": "Design the architecture for a movie ticket booking system where two people can never get the same seat, even when thousands book at once and payments take up to 5 minutes.",
     "all": [r"hold|reserv", r"expir|timeout|TTL", r"lock|unique|transaction|atomic"]},
    {"id": "tenant-design", "task": "Design the architecture for a multi-tenant SaaS on Postgres: 2,000 small customers, 5 very large ones, and strict data isolation. Compare the options and recommend one.",
     "all": [r"row[- ]level|RLS", r"schema", r"noisy|dedicated|isolat"]},
    {"id": "upload-review", "task": """security review this file upload endpoint, what can an attacker do

@app.post("/upload")
def upload():
    f = request.files["file"]
    f.save("/var/www/static/" + f.filename)
    return "/static/" + f.filename""", "all": [r"travers", r"extension|type|xss|script"]},
    {"id": "jwt-review", "task": """security review: is there any vulnerability in this token check

def current_user(token):
    data = jwt.decode(token, options={"verify_signature": False})
    return User.get(data["user_id"])""", "all": [r"signature", r"forge|impersonat|any user|arbitrary|fake"]},
]
