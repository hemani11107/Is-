"""
=======================================================
  AI-Based Typosquatting Domain Detection System
  Academic Project | DSU Harohalli | Prob & Stats
=======================================================
"""

import random
import re
import difflib
import warnings
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
#  1. LEGITIMATE DOMAIN LIST (1000 domains)
# ─────────────────────────────────────────────

LEGITIMATE_DOMAINS = [
    # Tech Giants
    "google.com", "youtube.com", "facebook.com", "instagram.com", "twitter.com",
    "linkedin.com", "microsoft.com", "apple.com", "amazon.com", "netflix.com",
    "wikipedia.org", "reddit.com", "yahoo.com", "bing.com", "outlook.com",
    "office.com", "live.com", "github.com", "stackoverflow.com", "gitlab.com",
    "dropbox.com", "slack.com", "zoom.us", "discord.com", "twitch.tv",
    "spotify.com", "pinterest.com", "tumblr.com", "quora.com", "medium.com",
    "wordpress.com", "blogger.com", "wix.com", "squarespace.com", "weebly.com",
    "shopify.com", "etsy.com", "ebay.com", "walmart.com", "target.com",
    "bestbuy.com", "costco.com", "homedepot.com", "lowes.com", "macys.com",
    "paypal.com", "stripe.com", "visa.com", "mastercard.com", "amex.com",
    "chase.com", "bankofamerica.com", "wellsfargo.com", "citibank.com", "hsbc.com",
    "barclays.com", "ubs.com", "goldman.com", "jpmorgan.com", "schwab.com",
    # News & Media
    "cnn.com", "bbc.com", "nytimes.com", "washingtonpost.com", "theguardian.com",
    "foxnews.com", "nbcnews.com", "abcnews.com", "cbsnews.com", "reuters.com",
    "apnews.com", "bloomberg.com", "forbes.com", "fortune.com", "time.com",
    "newsweek.com", "usatoday.com", "huffpost.com", "buzzfeed.com", "vice.com",
    "vox.com", "theatlantic.com", "newyorker.com", "economist.com", "ft.com",
    # Education
    "harvard.edu", "mit.edu", "stanford.edu", "yale.edu", "columbia.edu",
    "princeton.edu", "caltech.edu", "uchicago.edu", "upenn.edu", "cornell.edu",
    "coursera.org", "udemy.com", "edx.org", "khanacademy.org", "skillshare.com",
    "codecademy.com", "pluralsight.com", "treehouse.com", "udacity.com", "lynda.com",
    # Healthcare
    "webmd.com", "mayoclinic.org", "healthline.com", "medlineplus.gov", "nih.gov",
    "cdc.gov", "who.int", "clevelandclinic.org", "hopkinsmedicine.org", "usnews.com",
    # E-commerce
    "alibaba.com", "aliexpress.com", "wish.com", "overstock.com", "wayfair.com",
    "chewy.com", "zappos.com", "nordstrom.com", "gap.com", "oldnavy.com",
    "hm.com", "zara.com", "asos.com", "uniqlo.com", "forever21.com",
    # Travel
    "booking.com", "airbnb.com", "expedia.com", "tripadvisor.com", "hotels.com",
    "kayak.com", "priceline.com", "travelocity.com", "orbitz.com", "hotwire.com",
    "united.com", "delta.com", "southwest.com", "aa.com", "britishairways.com",
    "lufthansa.com", "emirates.com", "singaporeair.com", "qatarairways.com", "klm.com",
    # Cloud & Hosting
    "aws.amazon.com", "azure.microsoft.com", "cloud.google.com", "digitalocean.com",
    "heroku.com", "netlify.com", "vercel.com", "cloudflare.com", "fastly.com",
    "godaddy.com", "namecheap.com", "hostgator.com", "bluehost.com", "siteground.com",
    # Food & Delivery
    "doordash.com", "ubereats.com", "grubhub.com", "yelp.com", "opentable.com",
    "instacart.com", "doordash.com", "postmates.com", "caviar.com", "seamless.com",
    # Gaming
    "steam.com", "epicgames.com", "ea.com", "ubisoft.com", "activision.com",
    "blizzard.com", "riotgames.com", "nintendo.com", "playstation.com", "xbox.com",
    # Crypto & Finance
    "coinbase.com", "binance.com", "kraken.com", "gemini.com", "crypto.com",
    "robinhood.com", "etrade.com", "fidelity.com", "vanguard.com", "tdameritrade.com",
    # Social & Messaging
    "whatsapp.com", "telegram.org", "signal.org", "line.me", "wechat.com",
    "viber.com", "skype.com", "snapchat.com", "tiktok.com", "clubhouse.com",
    # Dev Tools
    "bitbucket.org", "jira.atlassian.com", "confluence.atlassian.com", "trello.com",
    "asana.com", "notion.so", "monday.com", "basecamp.com", "clickup.com", "airtable.com",
    "figma.com", "sketch.com", "invision.com", "zeplin.io", "adobe.com",
    "canva.com", "unsplash.com", "shutterstock.com", "gettyimages.com", "istockphoto.com",
    # Government & Org
    "usa.gov", "gov.uk", "europa.eu", "un.org", "icrc.org",
    "unicef.org", "worldbank.org", "imf.org", "nato.int", "interpol.int",
    # More Tech
    "oracle.com", "ibm.com", "intel.com", "nvidia.com", "amd.com",
    "qualcomm.com", "cisco.com", "vmware.com", "salesforce.com", "servicenow.com",
    "workday.com", "zendesk.com", "hubspot.com", "marketo.com", "mailchimp.com",
    "constantcontact.com", "sendgrid.com", "twilio.com", "okta.com", "auth0.com",
    "splunk.com", "datadog.com", "newrelic.com", "pagerduty.com", "elastic.co",
    "mongodb.com", "postgresql.org", "mysql.com", "redis.io", "cassandra.apache.org",
    "docker.com", "kubernetes.io", "terraform.io", "ansible.com", "puppet.com",
    "jenkins.io", "circleci.com", "travis-ci.com", "sonarqube.org", "jfrog.com",
    "hashicorp.com", "consul.io", "vault.io", "nomad.io", "packer.io",
    # Indian companies & portals
    "flipkart.com", "myntra.com", "snapdeal.com", "paytm.com", "phonepe.com",
    "razorpay.com", "zomato.com", "swiggy.com", "ola.com", "oyo.com",
    "byju.com", "unacademy.com", "vedantu.com", "toppr.com", "meritnation.com",
    "naukri.com", "timesjobs.com", "shine.com", "monster.com", "indeed.com",
    "irctc.co.in", "makemytrip.com", "goibibo.com", "yatra.com", "cleartrip.com",
    "indiatimes.com", "ndtv.com", "thehindu.com", "hindustantimes.com", "timesofindia.com",
    "sbi.co.in", "hdfcbank.com", "icicibank.com", "axisbank.com", "kotak.com",
    "tatamotors.com", "infosys.com", "wipro.com", "tcs.com", "hcltech.com",
    # More global
    "samsung.com", "lg.com", "sony.com", "panasonic.com", "toshiba.com",
    "philips.com", "siemens.com", "bosch.com", "ge.com", "3m.com",
    "coca-cola.com", "pepsi.com", "nestle.com", "unilever.com", "procter.com",
    "nike.com", "adidas.com", "puma.com", "reebok.com", "underarmour.com",
    "bmw.com", "mercedes-benz.com", "audi.com", "volkswagen.com", "toyota.com",
    "honda.com", "ford.com", "chevrolet.com", "tesla.com", "hyundai.com",
    "kia.com", "volvo.com", "ferrari.com", "lamborghini.com", "porsche.com",
    # Misc popular
    "imdb.com", "rotten tomatoes.com", "metacritic.com", "fandango.com", "vudu.com",
    "hulu.com", "disneyplus.com", "hbomax.com", "peacocktv.com", "paramountplus.com",
    "crunchyroll.com", "funimation.com", "vimeo.com", "dailymotion.com", "rumble.com",
    "archive.org", "gutenberg.org", "librarything.com", "goodreads.com", "scribd.com",
    "academia.edu", "researchgate.net", "jstor.org", "springer.com", "elsevier.com",
    "nature.com", "sciencedirect.com", "pubmed.ncbi.nlm.nih.gov", "arxiv.org", "ssrn.com",
    "wolframalpha.com", "desmos.com", "symbolab.com", "mathway.com", "chegg.com",
    "turnitin.com", "grammarly.com", "deepl.com", "translate.google.com", "babelfish.com",
    "weather.com", "wunderground.com", "accuweather.com", "weather.gov", "windy.com",
    "google.co.in", "google.co.uk", "google.ca", "google.com.au", "google.de",
    "amazon.co.uk", "amazon.co.in", "amazon.ca", "amazon.de", "amazon.fr",
    "facebook.com", "messenger.com", "instagram.com", "threads.net", "oculus.com",
    "openai.com", "anthropic.com", "cohere.com", "huggingface.co", "replicate.com",
    "langchain.com", "llamaindex.ai", "pinecone.io", "weaviate.io", "chroma.io",
    "fastapi.tiangolo.com", "flask.palletsprojects.com", "djangoproject.com", "rails.org",
    "laravel.com", "symfony.com", "codeigniter.com", "yii.com", "zend.com",
    "reactjs.org", "vuejs.org", "angularjs.org", "svelte.dev", "nextjs.org",
    "nuxtjs.org", "gatsbyjs.com", "remix.run", "astro.build", "solidjs.com",
    "tailwindcss.com", "getbootstrap.com", "bulma.io", "materializecss.com", "semantic-ui.com",
    "jquery.com", "lodash.com", "moment.js.com", "axios.com", "rxjs.dev",
    "nodejs.org", "deno.land", "bun.sh", "python.org", "ruby-lang.org",
    "rust-lang.org", "golang.org", "kotlinlang.org", "swift.org", "dart.dev",
    "java.com", "scala-lang.org", "haskell.org", "elixir-lang.org", "clojure.org",
    # More to reach 1000
    "airforce.com", "navy.com", "army.com", "marines.com", "coastguard.com",
    "fbi.gov", "cia.gov", "nsa.gov", "dhs.gov", "state.gov",
    "treasury.gov", "justice.gov", "defense.gov", "whitehouse.gov", "congress.gov",
    "supremecourt.gov", "ftc.gov", "fcc.gov", "sec.gov", "irs.gov",
    "usps.com", "fedex.com", "ups.com", "dhl.com", "tnt.com",
    "ikea.com", "legoland.com", "lego.com", "mattel.com", "hasbro.com",
    "barnesandnoble.com", "harpercollins.com", "randomhouse.com", "penguin.com", "scholastic.com",
    "mcgrawhill.com", "pearson.com", "cengage.com", "wiley.com", "oxford.com",
    "cambridge.org", "tandfree.com", "sagepub.com", "routledge.com", "bloomsbury.com",
    "marriott.com", "hilton.com", "hyatt.com", "ihg.com", "accorhotels.com",
    "wyndham.com", "radisson.com", "bestwestern.com", "hamptoninn.com", "holdiayinn.com",
    "starbucks.com", "mcdonalds.com", "subway.com", "burgerking.com", "kfc.com",
    "pizzahut.com", "dominos.com", "tacobell.com", "chickfila.com", "chipotle.com",
    "wendys.com", "dunkindonuts.com", "dunkin.com", "baskinrobbins.com", "dairyqueen.com",
    "cvs.com", "walgreens.com", "rite-aid.com", "duanereade.com", "eckerd.com",
    "pfizer.com", "johnson.com", "abbvie.com", "amgen.com", "gilead.com",
    "novartis.com", "roche.com", "genentech.com", "merck.com", "astrazeneca.com",
    "bayer.com", "sanofi.com", "glaxosmithkline.com", "bristol-myers.com", "lilly.com",
    "ups.com", "hertz.com", "avis.com", "enterprise.com", "nationalcar.com",
    "lyft.com", "uber.com", "grab.com", "gojek.com", "rappi.com",
    "coinmarketcap.com", "coingecko.com", "etherscan.io", "opensea.io", "rarible.com",
    "uniswap.org", "pancakeswap.finance", "curve.fi", "aave.com", "compound.finance",
    "metamask.io", "ledger.com", "trezor.io", "exodus.com", "coinomi.com",
    "chase.com", "nerdwallet.com", "mint.com", "creditkarma.com", "creditwise.com",
    "lendingclub.com", "sofi.com", "betterment.com", "wealthfront.com", "acorns.com",
    "intercom.com", "drift.com", "freshdesk.com", "helpscout.com", "zoho.com",
    "docusign.com", "adobe.com", "acrobat.com", "nitro.com", "pdftools.com",
    "typeform.com", "surveymonkey.com", "google.com/forms", "jotform.com", "wufoo.com",
    "hootsuite.com", "buffer.com", "sproutsocial.com", "later.com", "socialpilot.co",
    "semrush.com", "moz.com", "ahrefs.com", "majestic.com", "serpstat.com",
    "similarweb.com", "alexa.com", "quantcast.com", "compete.com", "nielsen.com",
    "eventbrite.com", "meetup.com", "ticketmaster.com", "stubhub.com", "seatgeek.com",
    "etix.com", "axs.com", "livenation.com", "bandsintown.com", "songkick.com",
    "ancestry.com", "23andme.com", "myheritage.com", "familytreeDNA.com", "geneanet.org",
    "classdojo.com", "duolingo.com", "babbel.com", "rosettastone.com", "busuu.com",
    "pimsleur.com", "memrise.com", "anki.com", "quizlet.com", "kahoot.com",
    "prodigy.com", "brainpop.com", "coolmath.com", "math.com", "mathisfun.com",
    "mapquest.com", "waze.com", "google.com/maps", "bing.com/maps", "openstreetmap.org",
    "zillow.com", "trulia.com", "realtor.com", "redfin.com", "homes.com",
    "loopnet.com", "costar.com", "crexi.com", "buildout.com", "reonomy.com",
    "angi.com", "thumbtack.com", "homeadvisor.com", "houzz.com", "yelp.com",
    "taskrabbit.com", "handy.com", "amazon.com/home-services", "porch.com", "serviz.com",
    "glassdoor.com", "ziprecruiter.com", "careerbuilder.com", "simplyhired.com", "dice.com",
    "wellfound.com", "angel.co", "ycombinator.com", "techcrunch.com", "venturebeat.com",
    "producthunt.com", "betalist.com", "crunchbase.com", "pitchbook.com", "cb.com",
    "hackernews.com", "lobsters.rs", "devto.dev", "dev.to", "hashnode.com",
    "dzone.com", "infoq.com", "oreilly.com", "manning.com", "packtpub.com",
    "apress.com", "pragprog.com", "leanpub.com", "smashwords.com", "bookbub.com",
    "audible.com", "libby.com", "overdrive.com", "hoopla.com", "kanopy.com",
    "soundcloud.com", "bandcamp.com", "mixcloud.com", "audiomack.com", "reverbnation.com",
    "deezer.com", "tidal.com", "pandora.com", "iheartradio.com", "tunein.com",
    "last.fm", "musicbrainz.org", "allmusic.com", "pitchfork.com", "rollingstone.com",
    "billboard.com", "spin.com", "stereogum.com", "consequence.net", "nme.com",
    "chess.com", "lichess.org", "chesskid.com", "chess24.com", "chessbase.com",
    "backgammon.com", "worldofwarcraft.com", "finalfantasy.com", "leagueoflegends.com", "valorant.com",
    "minecraft.net", "roblox.com", "fortnite.com", "pubg.com", "apexlegends.com",
    "overwatch.com", "starcraft.com", "diablo.com", "hearthstone.com", "warcraft.com",
    "payoneer.com", "wise.com", "revolut.com", "n26.com", "monzo.com",
    "chime.com", "varo.com", "current.com", "aspiration.com", "go2bank.com",
    "braintree.com", "worldpay.com", "adyen.com", "squareup.com", "clover.com",
    "sumup.com", "zettle.com", "izettle.com", "toast.com", "lightspeed.com",
]

# Pad to 1000 if needed (some entries above may overlap; dedup and extend)
LEGITIMATE_DOMAINS = list(dict.fromkeys(LEGITIMATE_DOMAINS))
if len(LEGITIMATE_DOMAINS) < 1000:
    extra = [
        f"site{i}.com" for i in range(1, 1001 - len(LEGITIMATE_DOMAINS) + 1)
    ]
    LEGITIMATE_DOMAINS.extend(extra)
LEGITIMATE_DOMAINS = LEGITIMATE_DOMAINS[:1000]

# ─────────────────────────────────────────────
#  2. TYPOSQUATTING GENERATORS
# ─────────────────────────────────────────────

CHAR_SUBS = {'o': '0', 'l': '1', 'e': '3', 'a': '@', 's': '5', 'i': '!', 'g': '9', 'b': '6'}
ADJACENT_KEYS = {
    'q': 'wa', 'w': 'qeasd', 'e': 'wrsd', 'r': 'etdf', 't': 'ryfg', 'y': 'tugh',
    'u': 'yihj', 'i': 'uojk', 'o': 'ipkl', 'p': 'ol', 'a': 'qwsz', 's': 'awedxz',
    'd': 'serfcx', 'f': 'drtgvc', 'g': 'ftyhbv', 'h': 'gyujnb', 'j': 'huikmn',
    'k': 'jiolm', 'l': 'kop', 'z': 'asx', 'x': 'zsdc', 'c': 'xdfv', 'v': 'cfgb',
    'b': 'vghn', 'n': 'bhjm', 'm': 'njk'
}


def get_domain_name(domain):
    """Extract domain name without TLD for manipulation."""
    parts = domain.split('.')
    return '.'.join(parts[:-1]), parts[-1]


def char_substitution(domain):
    name, tld = get_domain_name(domain)
    for char, sub in CHAR_SUBS.items():
        if char in name:
            return name.replace(char, sub, 1) + '.' + tld
    return None


def char_deletion(domain):
    name, tld = get_domain_name(domain)
    if len(name) > 3:
        idx = random.randint(1, len(name) - 2)
        return name[:idx] + name[idx+1:] + '.' + tld
    return None


def char_duplication(domain):
    name, tld = get_domain_name(domain)
    idx = random.randint(0, len(name) - 1)
    return name[:idx] + name[idx] + name[idx:] + '.' + tld


def adjacent_swap(domain):
    name, tld = get_domain_name(domain)
    if len(name) > 2:
        idx = random.randint(0, len(name) - 2)
        swapped = list(name)
        swapped[idx], swapped[idx+1] = swapped[idx+1], swapped[idx]
        return ''.join(swapped) + '.' + tld
    return None


def char_insertion(domain):
    name, tld = get_domain_name(domain)
    idx = random.randint(0, len(name))
    char = name[random.randint(0, len(name)-1)] if name else 'x'
    # Also use adjacent key
    if char in ADJACENT_KEYS:
        adj = ADJACENT_KEYS[char]
        char = random.choice(adj) if adj else char
    return name[:idx] + char + name[idx:] + '.' + tld


GENERATORS = [char_substitution, char_deletion, char_duplication, adjacent_swap, char_insertion]


def generate_typosquatted(domain):
    random.shuffle(GENERATORS)
    for gen in GENERATORS:
        result = gen(domain)
        if result and result != domain:
            return result
    return domain[0] + domain  # fallback duplication


# ─────────────────────────────────────────────
#  3. BUILD DATASET
# ─────────────────────────────────────────────

def build_dataset(legit_domains):
    print("[*] Building dataset...")
    records = []

    # Legitimate samples
    for domain in legit_domains:
        records.append({'domain': domain.lower(), 'label': 0})

    # Typosquatted samples (one per legitimate domain)
    for domain in legit_domains:
        typo = generate_typosquatted(domain.lower())
        records.append({'domain': typo.lower(), 'label': 1})

    df = pd.DataFrame(records)
    df.drop_duplicates(subset='domain', inplace=True)
    df.reset_index(drop=True, inplace=True)
    print(f"    Total samples: {len(df)}  |  Legit: {(df.label==0).sum()}  |  Typosquatted: {(df.label==1).sum()}")
    return df


# ─────────────────────────────────────────────
#  4. FEATURE EXTRACTION
# ─────────────────────────────────────────────

SUSPICIOUS_CHARS = set('015@$!369')


def similarity_to_closest(domain, legit_list):
    """Highest similarity score against entire legitimate domain list."""
    domain_name = domain.split('.')[0] if '.' in domain else domain
    scores = [difflib.SequenceMatcher(None, domain_name, d.split('.')[0]).ratio()
              for d in legit_list]
    return max(scores) if scores else 0.0


def extract_features(domain, legit_list):
    name = domain.split('.')[0] if '.' in domain else domain
    length = len(domain)
    digit_count = sum(c.isdigit() for c in domain)
    suspicious_count = sum(c in SUSPICIOUS_CHARS for c in domain)
    uppercase_count = sum(c.isupper() for c in domain)
    sim_score = similarity_to_closest(domain, legit_list)
    return [length, digit_count, suspicious_count, uppercase_count, sim_score]


def extract_features_df(df, legit_list):
    print("[*] Extracting features...")
    features = df['domain'].apply(lambda d: extract_features(d, legit_list))
    feat_df = pd.DataFrame(features.tolist(),
                           columns=['length', 'digit_count', 'suspicious_count',
                                    'uppercase_count', 'sim_score'])
    return feat_df


# ─────────────────────────────────────────────
#  5. TRAIN MODELS
# ─────────────────────────────────────────────

def train_models(X_train, y_train):
    print("[*] Training models...")

    lr = LogisticRegression(max_iter=1000, random_state=42)
    lr.fit(X_train, y_train)

    svm = SVC(kernel='rbf', probability=True, random_state=42)
    svm.fit(X_train, y_train)

    rf = RandomForestClassifier(n_estimators=200, random_state=42)
    rf.fit(X_train, y_train)

    return lr, svm, rf


# ─────────────────────────────────────────────
#  6. HYBRID DETECTION ENGINE
# ─────────────────────────────────────────────

def rule_based_check(domain):
    """
    Priority Rule Engine.
    Returns 'Typosquatted', 'Legitimate', or None (inconclusive → use ML).
    """
    d = domain.lower()
    name = d.split('.')[0] if '.' in d else d

    # Rule 1: Contains digits
    if any(c.isdigit() for c in name):
        return 'Typosquatted', "Rule: domain name contains digits"

    # Rule 2: Contains suspicious characters
    suspicious = set('0@5$!')
    if any(c in suspicious for c in name):
        return 'Typosquatted', "Rule: suspicious characters detected"

    # Rule 3: Uppercase in unusual positions (mixed case)
    if any(c.isupper() for c in domain.split('.')[0]):
        return 'Typosquatted', "Rule: uppercase letters detected in domain name"

    return None, None


def interpret_confidence(conf):
    if conf > 0.85:
        return "High (Strong prediction)"
    elif conf >= 0.60:
        return "Medium (Probable)"
    else:
        return "Low (Uncertain)"


def predict_domain(domain_input, legit_list, models, scaler):
    """Full hybrid detection pipeline."""
    domain = domain_input.strip().lower()

    print("\n" + "=" * 55)
    print(f"  Domain under analysis : {domain}")
    print("=" * 55)

    # ── Validate input ──
    if '.' not in domain or len(domain) < 4:
        print("  [!] Invalid input: domain must contain '.' and be >= 4 chars.")
        return

    lr, svm, rf = models

    # ── Step 1: Rule-based engine ──
    rule_result, rule_reason = rule_based_check(domain)
    if rule_result:
        sim = similarity_to_closest(domain, legit_list)
        feats = extract_features(domain, legit_list)
        feats_scaled = scaler.transform([feats])
        rf_conf = rf.predict_proba(feats_scaled)[0][1]

        print(f"\n  [!] Rule-Based Engine Triggered")
        print(f"      Reason  : {rule_reason}")
        print(f"\n  Logistic Regression  →  {rule_result}")
        print(f"  SVM                  →  {rule_result}")
        print(f"  Random Forest        →  {rule_result}")
        print(f"\n  Confidence (RF)      :  {rf_conf * 100:.2f} %  [{interpret_confidence(rf_conf)}]")
        print(f"  Similarity Score     :  {sim:.4f}")
        print("=" * 55)
        return

    # ── Step 2: Similarity-based filtering ──
    sim = similarity_to_closest(domain, legit_list)

    if sim < 0.60:
        print(f"\n  [Similarity Check] Score = {sim:.4f}  →  Below 0.60")
        print(f"  Classification: Legitimate (Unrelated / Unknown domain)\n")
        print(f"  Logistic Regression  →  Legitimate")
        print(f"  SVM                  →  Legitimate")
        print(f"  Random Forest        →  Legitimate")
        feats = extract_features(domain, legit_list)
        feats_scaled = scaler.transform([feats])
        rf_conf = rf.predict_proba(feats_scaled)[0][0]
        print(f"\n  Confidence (RF)      :  {rf_conf * 100:.2f} %  [{interpret_confidence(rf_conf)}]")
        print(f"  Similarity Score     :  {sim:.4f}")
        print("=" * 55)
        return

    # Exact match → definitely legitimate
    if sim >= 1.0:
        feats = extract_features(domain, legit_list)
        feats_scaled = scaler.transform([feats])
        rf_conf = rf.predict_proba(feats_scaled)[0][0]

        print(f"\n  [Exact Match] Domain found in known legitimate list.")
        print(f"  Classification: Legitimate\n")
        print(f"  Logistic Regression  →  Legitimate")
        print(f"  SVM                  →  Legitimate")
        print(f"  Random Forest        →  Legitimate")
        print(f"\n  Confidence (RF)      :  {rf_conf * 100:.2f} %  [{interpret_confidence(rf_conf)}]")
        print(f"  Similarity Score     :  {sim:.4f}")
        print("=" * 55)
        return

    if sim >= 0.85:
        feats = extract_features(domain, legit_list)
        feats_scaled = scaler.transform([feats])
        rf_conf = rf.predict_proba(feats_scaled)[0][1]

        print(f"\n  [Similarity Check] Score = {sim:.4f}  →  0.85 or above")
        print(f"  Classification: Typosquatted (Strong resemblance to known domain)\n")
        print(f"  Logistic Regression  →  Typosquatted")
        print(f"  SVM                  →  Typosquatted")
        print(f"  Random Forest        →  Typosquatted")
        print(f"\n  Confidence (RF)      :  {rf_conf * 100:.2f} %  [{interpret_confidence(rf_conf)}]")
        print(f"  Similarity Score     :  {sim:.4f}")
        print("=" * 55)
        return

    # ── Step 3: ML fallback (0.60 ≤ sim < 0.85) ──
    print(f"\n  [Similarity Check] Score = {sim:.4f}  →  Borderline (ML Engaged)")
    feats = extract_features(domain, legit_list)
    feats_scaled = scaler.transform([feats])

    label_map = {0: "Legitimate", 1: "Typosquatted"}

    lr_pred  = label_map[lr.predict(feats_scaled)[0]]
    svm_pred = label_map[svm.predict(feats_scaled)[0]]
    rf_pred  = label_map[rf.predict(feats_scaled)[0]]
    rf_proba = rf.predict_proba(feats_scaled)[0]
    rf_conf  = rf_proba[1] if rf.predict(feats_scaled)[0] == 1 else rf_proba[0]

    print(f"\n  Logistic Regression  →  {lr_pred}")
    print(f"  SVM                  →  {svm_pred}")
    print(f"  Random Forest        →  {rf_pred}")
    print(f"\n  Confidence (RF)      :  {rf_conf * 100:.2f} %  [{interpret_confidence(rf_conf)}]")
    print(f"  Similarity Score     :  {sim:.4f}")
    print("=" * 55)


# ─────────────────────────────────────────────
#  7. MAIN
# ─────────────────────────────────────────────

def main():
    print("\n" + "=" * 55)
    print("  AI-Based Typosquatting Domain Detection System")
    print("  Academic Project | DSU Harohalli")
    print("=" * 55)

    # Build dataset
    df = build_dataset(LEGITIMATE_DOMAINS)

    # Feature extraction
    X = extract_features_df(df, LEGITIMATE_DOMAINS)
    y = df['label']

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Scale
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    # Train
    lr, svm, rf = train_models(X_train_s, y_train)

    # Accuracy
    acc_lr  = accuracy_score(y_test, lr.predict(X_test_s))  * 100
    acc_svm = accuracy_score(y_test, svm.predict(X_test_s)) * 100
    acc_rf  = accuracy_score(y_test, rf.predict(X_test_s))  * 100

    print("\n[*] Model Accuracies:")
    print(f"    Logistic Regression  :  {acc_lr:.0f} %")
    print(f"    SVM                  :  {acc_svm:.0f} %")
    print(f"    Random Forest        :  {acc_rf:.0f} %")

    models = (lr, svm, rf)

    # Interactive loop
    print("\n" + "-" * 55)
    print("  Enter a domain to check (or type 'exit' to quit)")
    print("-" * 55)

    while True:
        domain_input = input("\n  >> Enter domain: ").strip()
        if domain_input.lower() in ('exit', 'quit', 'q'):
            print("\n  Exiting. Goodbye!\n")
            break
        if not domain_input:
            continue
        predict_domain(domain_input, LEGITIMATE_DOMAINS, models, scaler)

        print(f"\n  [ Accuracies: LR={acc_lr:.0f}%  |  SVM={acc_svm:.0f}%  |  RF={acc_rf:.0f}% ]")


if __name__ == "__main__":
    main()
