package experiments;

import java.util.ArrayList;
import java.util.List;
import experiments.utils.EvalDataUtility;

public final class CsvEvaluation extends EvalHyperAgents {
    public static void main(String[] args) {
        PLAYOUT_COUNT = Integer.parseInt(args[0]);
        TURN_LIMIT = Integer.parseInt(args[1]);
        CsvEvaluation execution = new CsvEvaluation();
        List<String> games = new ArrayList<>();
        List<String> agents = new ArrayList<>();
        for (int i = 2; i < args.length; i += 2) {
            if (args[i].equals("--game")) games.add(args[i + 1]);
            else if (args[i].equals("--agent")) agents.add(args[i + 1]);
            else throw new IllegalArgumentException(args[i]);
        }
        execution.gameStrings = games.isEmpty() ? EvalDataUtility.evalGames : games;
        execution.agentStrings = agents.isEmpty() ? EvalDataUtility.evalAgents : agents;
        execution.gameStartIndex = 0;
        execution.agentStartIndex = 0;
        execution.iterationStartIndex = 0;
        execution.agentSubList = new int[] {0, execution.agentStrings.size() - 1};
        execution.startExperiment();
    }
}
