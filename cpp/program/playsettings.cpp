#include "../program/playsettings.h"

#include "../program/setup.h"

PlaySettings::PlaySettings()
  :logSearchTreeOptions(Setup::defaultLogSearchTreeOptions())
{}
PlaySettings::~PlaySettings() = default;

PlaySettings PlaySettings::loadForMatch(ConfigParser& cfg) {
  PlaySettings playSettings;
  playSettings.allowResignation = cfg.getBool("allowResignation");
  if(playSettings.allowResignation) {
    playSettings.resignThreshold = cfg.getDouble("resignThreshold",-1.0,0.0); //Threshold on [-1,1], regardless of winLossUtilityFactor
    playSettings.resignConsecTurns = cfg.getInt("resignConsecTurns",1,100);
  }
  else {
    //Not needed when resignation is off, but a config may still set them for when it is turned on.
    cfg.markKeyUsed("resignThreshold");
    cfg.markKeyUsed("resignConsecTurns");
  }
  playSettings.compensateKomiVisits = cfg.getIntOr("compensateKomiVisits",1,10000,100);
  playSettings.komiBidding = cfg.getBoolOr("komiBidding",false);
  playSettings.initGamesWithPolicy =  cfg.getBoolOr("initGamesWithPolicy",false);
  if(playSettings.initGamesWithPolicy) {
    playSettings.policyInitAreaProp = cfg.getDouble("policyInitAreaProp",0.0,1.0);
    playSettings.startPosesPolicyInitAreaProp = cfg.getDoubleOr("startPosesPolicyInitAreaProp",0.0,1.0,0.0);
    playSettings.compensateAfterPolicyInitProb = cfg.getDoubleOr("compensateAfterPolicyInitProb",0.0,1.0,1.0);
    playSettings.policyInitGammaShape = cfg.getDoubleOr("policyInitGammaShape",0.5,100.0,1.0);
    playSettings.policyInitAreaTemperature = cfg.getDoubleOr("policyInitAreaTemperature",0.1,5.0,1.0);
  }
  playSettings.dynamicSelfKomiBonusMin = cfg.getDoubleOr("dynamicSelfKomiBonusMin",-100.0,100.0,0.0);
  playSettings.dynamicSelfKomiBonusMax = cfg.getDoubleOr("dynamicSelfKomiBonusMax",-100.0,100.0,0.0);
  playSettings.dynamicSelfKomiWinLossMin = cfg.getDoubleOr("dynamicSelfKomiWinLossMin",-1.0,1.0,-1.0);
  playSettings.dynamicSelfKomiWinLossMax = cfg.getDoubleOr("dynamicSelfKomiWinLossMax",-1.0,1.0,1.0);
  if(playSettings.dynamicSelfKomiBonusMin > playSettings.dynamicSelfKomiBonusMax)
    throw StringError("dynamicSelfKomiBonusMin > dynamicSelfKomiBonusMax");
  if(playSettings.dynamicSelfKomiWinLossMin > playSettings.dynamicSelfKomiWinLossMax)
    throw StringError("dynamicSelfKomiWinLossMin > dynamicSelfKomiWinLossMax");

  playSettings.recordTimePerMove = true;
  playSettings.logSearchTreeOptions = Setup::loadLogSearchTreeOptions(cfg);
  return playSettings;
}

PlaySettings PlaySettings::loadForGatekeeper(ConfigParser& cfg) {
  PlaySettings playSettings;
  if(cfg.contains("komiBidding") && cfg.getBool("komiBidding"))
    throw StringError("komiBidding is only supported for matches");
  playSettings.allowResignation = cfg.getBool("allowResignation");
  if(playSettings.allowResignation) {
    playSettings.resignThreshold = cfg.getDouble("resignThreshold",-1.0,0.0); //Threshold on [-1,1], regardless of winLossUtilityFactor
    playSettings.resignConsecTurns = cfg.getInt("resignConsecTurns",1,100);
  }
  else {
    //Not needed when resignation is off, but a config may still set them for when it is turned on.
    cfg.markKeyUsed("resignThreshold");
    cfg.markKeyUsed("resignConsecTurns");
  }
  playSettings.compensateKomiVisits = cfg.getIntOr("compensateKomiVisits",1,10000,100);
  playSettings.logSearchTreeOptions = Setup::loadLogSearchTreeOptions(cfg);
  return playSettings;
}

PlaySettings PlaySettings::loadForSelfplay(ConfigParser& cfg, bool isDistributed) {
  PlaySettings playSettings;
  if(cfg.contains("komiBidding") && cfg.getBool("komiBidding"))
    throw StringError("komiBidding is only supported for matches");
  playSettings.initGamesWithPolicy = cfg.getBool("initGamesWithPolicy");
  playSettings.policyInitAreaProp = cfg.getDoubleOr("policyInitAreaProp",0.0,1.0,0.04);
  playSettings.startPosesPolicyInitAreaProp = cfg.getDoubleOr("startPosesPolicyInitAreaProp",0.0,1.0,0.0);
  playSettings.compensateAfterPolicyInitProb = cfg.getDouble("compensateAfterPolicyInitProb",0.0,1.0);
  playSettings.policyInitGammaShape = cfg.getDoubleOr("policyInitGammaShape",0.5,100.0,1.0);
  playSettings.sidePositionProb =
    //forkSidePositionProb is the legacy name, included for backward compatibility
    (cfg.contains("forkSidePositionProb") && !cfg.contains("sidePositionProb")) ?
    cfg.getDouble("forkSidePositionProb",0.0,1.0) : cfg.getDouble("sidePositionProb",0.0,1.0);

  playSettings.policyInitAreaTemperature = cfg.getDoubleOr("policyInitAreaTemperature",0.1,5.0,1.0);
  playSettings.handicapTemperature = cfg.getDoubleOr("handicapTemperature",0.1,5.0,1.0);

  playSettings.compensateKomiVisits = cfg.getIntOr("compensateKomiVisits",1,10000,20);
  // Go ahead and use a different default for distributed, so we don't have to wait for all users to switch to set a config line for it
  if(isDistributed)
    playSettings.flipKomiProbWhenNoCompensate = cfg.getDoubleOr("flipKomiProbWhenNoCompensate",0.0,1.0,0.25);
  else
    playSettings.flipKomiProbWhenNoCompensate = cfg.getDoubleOr("flipKomiProbWhenNoCompensate",0.0,1.0,0.0);
  playSettings.estimateLeadVisits = cfg.getIntOr("estimateLeadVisits",1,10000,6);
  playSettings.estimateLeadProb = cfg.getDoubleOr("estimateLeadProb",0.0,1.0,0.0);
  playSettings.fancyKomiVarying = cfg.getBoolOr("fancyKomiVarying",false);

  playSettings.earlyForkGameProb = cfg.getDouble("earlyForkGameProb",0.0,0.5);
  playSettings.earlyForkGameExpectedMoveProp = cfg.getDouble("earlyForkGameExpectedMoveProp",0.0,1.0);
  playSettings.forkGameProb = cfg.getDouble("forkGameProb",0,0.5);
  playSettings.forkGameMinChoices = cfg.getInt("forkGameMinChoices",1,100);
  playSettings.earlyForkGameMaxChoices = cfg.getInt("earlyForkGameMaxChoices",1,100);
  playSettings.forkGameMaxChoices = cfg.getInt("forkGameMaxChoices",1,100);
  playSettings.cheapSearchProb = cfg.getDouble("cheapSearchProb",0.0,1.0);
  playSettings.cheapSearchVisits = cfg.getInt("cheapSearchVisits",1,10000000);
  playSettings.cheapSearchTargetWeight = cfg.getFloat("cheapSearchTargetWeight",0.0f,1.0f);
  playSettings.reduceVisits = cfg.getBool("reduceVisits");
  playSettings.reduceVisitsThreshold = cfg.getDouble("reduceVisitsThreshold",0.0,0.999999);
  playSettings.reduceVisitsThresholdLookback = cfg.getInt("reduceVisitsThresholdLookback",1,1000);
  playSettings.reducedVisitsMin = cfg.getInt("reducedVisitsMin",1,10000000);
  playSettings.reducedVisitsWeight = cfg.getFloat("reducedVisitsWeight",0.0f,1.0f);
  playSettings.policySurpriseDataWeight = cfg.getDouble("policySurpriseDataWeight",0.0,1.0);
  playSettings.valueSurpriseDataWeight = cfg.getDouble("valueSurpriseDataWeight",0.0,1.0);
  playSettings.useSearchValueSurprise = cfg.getBoolOr("useSearchValueSurprise",false);
  playSettings.scaleDataWeight = cfg.getDoubleOr("scaleDataWeight",0.01,10.0,1.0);
  playSettings.useReanalyze = cfg.getBoolOr("useReanalyze",false);
  if(playSettings.useReanalyze) {
    playSettings.reanalyzeProp = cfg.getDouble("reanalyzeProp",0.0,1.0);
    playSettings.reanalyzePolicySurpriseWeight = cfg.getDouble("reanalyzePolicySurpriseWeight",0.0,100.0);
    playSettings.reanalyzeValueSurpriseWeight = cfg.getDouble("reanalyzeValueSurpriseWeight",0.0,100.0);
    playSettings.reanalyzeSurpriseExponent = cfg.getDouble("reanalyzeSurpriseExponent",0.0,10.0);
    playSettings.reanalyzeUseOutcomeTargets = cfg.getBool("reanalyzeUseOutcomeTargets");
  }
  playSettings.handicapAsymmetricPlayoutProb = cfg.getDouble("handicapAsymmetricPlayoutProb",0.0,1.0);
  playSettings.normalAsymmetricPlayoutProb = cfg.getDouble("normalAsymmetricPlayoutProb",0.0,1.0);
  playSettings.maxAsymmetricRatio = cfg.getDouble("maxAsymmetricRatio",1.0,100.0);
  playSettings.minAsymmetricCompensateKomiProb = cfg.getDouble("minAsymmetricCompensateKomiProb",0.0,1.0);
  playSettings.sekiForkHackProb = cfg.getDoubleOr("sekiForkHackProb",0.0,1.0,0.0);
  playSettings.forSelfPlay = true;
  playSettings.logSearchTreeOptions = Setup::loadLogSearchTreeOptions(cfg);

  if(playSettings.policySurpriseDataWeight + playSettings.valueSurpriseDataWeight > 1.0)
    throw StringError("policySurpriseDataWeight + valueSurpriseDataWeight > 1.0");

  //In an asymmetric game, the side without the advantage searches with as little as 2/(maxAsymmetricRatio+1) of the
  //visits it otherwise would, and self-play requires every search to have at least 5. Check the smallest searches
  //here rather than failing partway through a run. Full searches use maxVisits, which is not known here.
  if(playSettings.handicapAsymmetricPlayoutProb > 0.0 || playSettings.normalAsymmetricPlayoutProb > 0.0) {
    const double minFactor = 2.0 / (playSettings.maxAsymmetricRatio + 1.0);
    if(playSettings.cheapSearchProb > 0.0 && round(playSettings.cheapSearchVisits * minFactor) < 5)
      throw StringError("cheapSearchVisits is too small for maxAsymmetricRatio: asymmetric games could search with fewer than 5 visits");
    if(playSettings.reduceVisits && round(playSettings.reducedVisitsMin * minFactor) < 5)
      throw StringError("reducedVisitsMin is too small for maxAsymmetricRatio: asymmetric games could search with fewer than 5 visits");
  }

  return playSettings;
}
