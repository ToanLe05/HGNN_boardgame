import java.util.Arrays;
import utils.LudiiGameWrapper;

public class PaperTransferChannels {
    public static void main(String[] args) {
        int sourceN = Integer.parseInt(args[2]);
        String[] sourceOptions = Arrays.copyOfRange(args, 3, 3 + sourceN);
        String[] targetOptions = Arrays.copyOfRange(args, 3 + sourceN, args.length);
        var source = LudiiGameWrapper.construct(args[0], sourceOptions);
        var target = LudiiGameWrapper.construct(args[1], targetOptions);
        System.out.println("STATE=" + Arrays.toString(target.stateTensorSourceChannels(source)));
        System.out.println("MOVE=" + Arrays.toString(target.moveTensorSourceChannels(source)));
    }
}
