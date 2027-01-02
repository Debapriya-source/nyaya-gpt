// Everyday online-shopping disputes are often worded without the word "consumer".
export function isConsumerDeliveryDispute(question) {
  const q = String(question || "").toLowerCase();
  if (/\b(customs|import(?:ed|ing|s)?|export(?:ed|ing|s)?|smuggl\w*|stolen|theft|police|drugs?|narcotics?)\b/.test(q))
    return false;
  const shop = /\b(amazon|flipkart|meesho|myntra|ajio|swiggy|zomato|bigbasket|blinkit|zepto|e-?commerce|online (?:order|shopping|purchase|store)|seller|merchant)\b/;
  const goods = /\b(parcels?|packages?|orders?|ordered|deliver(?:y|ed|ies)|products?|items?|goods)\b/;
  const problem = /\b(missing|damaged|wrong|not received|never received|didn['’]t receive|did not receive|not delivered|undelivered|empty|lost|defective|refund|replacement|broken|torn)\b/;
  const missingFromParcel =
    /\bmissing (?:product|item|goods)\b.*\b(?:parcel|package|order)\b|\b(?:parcel|package)\b.*\bmissing (?:product|item|goods)\b/;
  return (shop.test(q) && goods.test(q) && problem.test(q)) || missingFromParcel.test(q);
}
